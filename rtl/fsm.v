// tensor core control FSM — fence-post fixed, double-buffered
//
// PRIME state: one cycle between CLEAR and COMPUTE where k_step=0 is
// presented to the scratchpad with the pipeline catching up, so the
// first en-edge accumulates bank[0], not stale data.
// en and we_a are gated by their counters so they never fire on exit edges.
//
// Double buffering: the loader and compute sequences are two independent
// always blocks (disjoint register ownership — no multi-driver regs), tied
// together by a depth-1 handshake:
//   shadow_valid — set by the loader when it finishes writing a tile into
//                  wr_buf; cleared by the loader itself when `consume` fires.
//   consume      — combinational, asserted by the compute side exactly when
//                  it is about to swap onto the shadow tile (from IDLE or
//                  DONE, when shadow_valid is high).
// A second `start` is only accepted by the loader while lstate==L_IDLE and
// shadow_valid==0 (the previous shadow load has already been consumed) —
// this occupancy guard is what makes it impossible for the loader to
// overwrite a bank compute hasn't started reading yet. A `start` arriving
// before that is simply not sampled — no queue, depth-2 only.
// `load_ready` exposes that same condition so an external caller/testbench
// knows exactly when it's safe (and most useful) to pulse `start` again.
//
// a_strip_ok/b_strip_ok (from Fletcher-32 checks upstream, see tensor_core.v)
// tell the loader whether the A/B-strip on this LOAD cycle matched its
// checksum. A bad strip is dropped — not written as valid, and never
// retried — and the loader keeps sliding to the next k. Since a_flat*b_flat
// is the product actually accumulated, either operand being bad invalidates
// that k-term (see valid_flat_a & valid_flat_b gating in tensor_core.v).
// a_bad_mask/b_bad_mask record exactly which k's were dropped per buffer —
// bit k set means that strip failed its checksum. Bit-indexed by dma_k,
// gated by we_a/we_b — NOT raw ld_cnt, which is one window ahead of when
// we_a/dma_k actually take effect and would silently check the wrong k
// (this was a real bug caught during development: gating on ld_cnt directly
// checked k against the *previous* k's data, and never checked k=K-1 at all,
// since ld_cnt never equals K-1 while also being <K in the same window it
// matters). Latched into shadow_bad_a/_b when a load completes, then
// captured into the compute side's a_bad_mask/b_bad_mask outputs alongside
// rd_buf at the same `consume` handshake — so both are valid alongside
// result/done, same standing as either. Completion is detected on
// ld_cnt==K+1, not K — the bit for the final k is written at the same edge
// ld_cnt reaches K, so latching the shadow snapshot one cycle later (K+1)
// avoids reading ld_bad_a/_b before that last non-blocking write has
// settled (same-edge race). Costs one extra cycle per tile, same kind of
// accepted cost as the double-buffering handshake cycle.
// Chosen over scalar counts specifically because counts can't disambiguate
// "1 k bad on both operands" from "2 different k's each bad on one operand"
// — both give the same pair of counts but a different number of terms
// actually missing from the sum. Masks resolve this exactly:
// popcount(a_bad_mask | b_bad_mask) is the true number of dropped terms.
//
// a_ecc_corrected/b_ecc_corrected (from the ECC decoders upstream, see
// tensor_core.v) tell the loader whether this LOAD cycle's strip had a
// single-bit error that was silently fixed — not dropped, result still
// correct. a_corrected_mask/b_corrected_mask record exactly which k's these
// were, using the identical ld_bad_a/shadow_bad_a/a_bad_mask machinery
// (same we_a/we_b/dma_k gating, same K+1 completion timing) rather than a
// new mechanism — it's the same class of "which k, not just how many"
// problem, so it gets the same fix already proven correct for the bad-strip
// masks.

module tensor_fsm #(parameter K=16)(
    input  wire clk, rst_n, start, a_strip_ok, b_strip_ok,
    input  wire a_ecc_corrected, b_ecc_corrected,
    output reg  clear, en,
    output reg  [$clog2(K)-1:0] k_step,
    output reg  we_a, we_b,
    output reg  [$clog2(K)-1:0] dma_k,
    output reg  drain, done,
    output wire wr_buf, rd_buf,
    output wire load_ready,
    output reg  [K-1:0] a_bad_mask,
    output reg  [K-1:0] b_bad_mask,
    output reg  [K-1:0] a_corrected_mask,
    output reg  [K-1:0] b_corrected_mask
);
    localparam IDLE=3'd0, CLEAR=3'd1, PRIME=3'd2, COMPUTE=3'd3, DRAIN_ST=3'd4, DONE_ST=3'd5;
    localparam L_IDLE=1'd0, L_LOAD=1'd1;

    // ── shared declarations (both blocks reference these) ──────────────────────
    reg        lstate;
    reg  [4:0] ld_cnt;
    reg        wr_buf_r;
    reg        shadow_valid;
    reg        shadow_buf;
    reg  [K-1:0] ld_bad_a [0:1];
    reg  [K-1:0] ld_bad_b [0:1];
    reg  [K-1:0] shadow_bad_a;
    reg  [K-1:0] shadow_bad_b;
    reg  [K-1:0] ld_corr_a [0:1];
    reg  [K-1:0] ld_corr_b [0:1];
    reg  [K-1:0] shadow_corr_a;
    reg  [K-1:0] shadow_corr_b;

    reg  [2:0] state, next;
    reg  [4:0] k_cnt;
    reg        rd_buf_r;

    assign wr_buf     = wr_buf_r;
    assign rd_buf     = rd_buf_r;
    assign load_ready = (lstate == L_IDLE) && !shadow_valid;

    // asserted exactly when compute is about to swap onto the shadow tile
    wire consume = shadow_valid && (state == IDLE || state == DONE_ST);

    // ── loader block ──────────────────────────────────────────────────────────
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lstate <= L_IDLE; ld_cnt <= 0; wr_buf_r <= 0;
            shadow_valid <= 0; shadow_buf <= 0;
            shadow_bad_a <= 0; shadow_bad_b <= 0;
            shadow_corr_a <= 0; shadow_corr_b <= 0;
            ld_bad_a[0] <= 0; ld_bad_a[1] <= 0;
            ld_bad_b[0] <= 0; ld_bad_b[1] <= 0;
            ld_corr_a[0] <= 0; ld_corr_a[1] <= 0;
            ld_corr_b[0] <= 0; ld_corr_b[1] <= 0;
            we_a <= 0; we_b <= 0; dma_k <= 0;
        end else begin
            // record checksum validity / ECC-correction for whichever slice
            // we_a/dma_k currently point at — these are already correctly
            // delayed to match scratchpad.v's own write timing (see header
            // comment).
            if (we_a) ld_bad_a[wr_buf_r][dma_k] <= !a_strip_ok;
            if (we_b) ld_bad_b[wr_buf_r][dma_k] <= !b_strip_ok;
            if (we_a) ld_corr_a[wr_buf_r][dma_k] <= a_ecc_corrected;
            if (we_b) ld_corr_b[wr_buf_r][dma_k] <= b_ecc_corrected;

            we_a <= 0; we_b <= 0;
            case (lstate)
                L_IDLE: begin
                    if (start && load_ready) begin
                        lstate <= L_LOAD;
                        ld_cnt <= 0;
                        ld_bad_a[wr_buf_r] <= 0;
                        ld_bad_b[wr_buf_r] <= 0;
                        ld_corr_a[wr_buf_r] <= 0;
                        ld_corr_b[wr_buf_r] <= 0;
                    end
                    if (consume) shadow_valid <= 0;
                end

                L_LOAD: begin
                    if (ld_cnt < K) begin
                        we_a  <= 1;
                        we_b  <= 1;
                        dma_k <= ld_cnt[$clog2(K)-1:0];
                    end
                    ld_cnt <= ld_cnt + 1;
                    // K+1, not K: gives the final bit's write (above, same
                    // edge ld_cnt reaches K) one full cycle to settle into
                    // ld_bad_a/_b before this snapshot reads them.
                    if (ld_cnt == K+1) begin
                        lstate       <= L_IDLE;
                        shadow_valid <= 1;
                        shadow_buf   <= wr_buf_r;
                        shadow_bad_a <= ld_bad_a[wr_buf_r];
                        shadow_bad_b <= ld_bad_b[wr_buf_r];
                        shadow_corr_a <= ld_corr_a[wr_buf_r];
                        shadow_corr_b <= ld_corr_b[wr_buf_r];
                        wr_buf_r     <= ~wr_buf_r;
                    end
                    // consume can't fire mid-load: shadow_valid is already 1
                    // only once this load completes, and a new load can't
                    // start until the guard clears it — no same-cycle hazard.
                end

                default: lstate <= L_IDLE;
            endcase
        end
    end

    // ── compute block ─────────────────────────────────────────────────────────
    always @(posedge clk or negedge rst_n)
        if (!rst_n) state <= IDLE; else state <= next;

    always @(*) begin
        next = state;
        case (state)
            IDLE:     if (consume)            next = CLEAR;
            CLEAR:                            next = PRIME;
            PRIME:                            next = COMPUTE;
            COMPUTE:  if (k_cnt == K)         next = DRAIN_ST;
            DRAIN_ST:                         next = DONE_ST;
            DONE_ST:  next = consume ? CLEAR : IDLE;
            default:                          next = IDLE;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            clear<=0; en<=0; k_step<=0; drain<=0; done<=0;
            k_cnt<=0; rd_buf_r<=0; a_bad_mask<=0; b_bad_mask<=0;
            a_corrected_mask<=0; b_corrected_mask<=0;
        end else begin
            clear<=0; en<=0; drain<=0; done<=0;
            case (state)
                IDLE: begin
                    k_cnt <= 0;
                    if (consume) begin
                        rd_buf_r   <= shadow_buf;
                        a_bad_mask <= shadow_bad_a;
                        b_bad_mask <= shadow_bad_b;
                        a_corrected_mask <= shadow_corr_a;
                        b_corrected_mask <= shadow_corr_b;
                    end
                end

                CLEAR: begin
                    clear  <= 1;
                    k_cnt  <= 0;
                    k_step <= 0;   // scratchpad will sample this during PRIME
                end

                PRIME: begin
                    // pipeline catch-up cycle:
                    //   during PRIME, k_step=0 sits on the scratchpad address;
                    //   at this edge, a_flat <= bank[0]  (data now valid)
                    // arm the first accumulate:
                    en     <= 1;   // high during first COMPUTE cycle
                    k_step <= 1;   // next address into the pipe
                    k_cnt  <= 1;   // one accumulate edge armed
                end

                COMPUTE: begin
                    // each cycle: accumulate edge fires on a_flat=bank[k_cnt-1]
                    // while k_step feeds the next slice into the pipe
                    if (k_cnt < K) begin
                        en    <= 1;
                        k_cnt <= k_cnt + 1;
                    end
                    // else: en stays 0 (default) — no 17th pulse
                    k_step <= k_step + 1;
                end

                DRAIN_ST: drain <= 1;

                DONE_ST: begin
                    done <= 1;
                    if (consume) begin
                        rd_buf_r   <= shadow_buf;
                        a_bad_mask <= shadow_bad_a;
                        b_bad_mask <= shadow_bad_b;
                        a_corrected_mask <= shadow_corr_a;
                        b_corrected_mask <= shadow_corr_b;
                    end
                end

                default: ;
            endcase
        end
    end
endmodule
