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
//
// Multi-tile loop: one `start` launches a whole M×N×K job of
// m_tiles × n_tiles C tiles, each accumulated over k_tiles K-chunks (sampled
// at `start`; 0 is treated as 1). The loader walks chunks itself — k
// innermost, then n, then m — starting the next one the moment the shadow
// bank frees up, so double buffering carries across every chunk boundary,
// not just between `start`s. Each chunk is loaded exactly like a single tile
// always was; the loader just tags it (shadow_first/shadow_last/m/n) and the
// compute side reads the tags at `consume`:
//   first chunk of a C tile — CLEAR pulses `clear` as before
//   later chunks            — CLEAR state still runs (keeps the scratchpad
//                             read pipeline timing identical) but `clear`
//                             stays low, so the accumulators carry over
//   last chunk              — COMPUTE → DRAIN → DONE as before
//   non-last chunk          — COMPUTE → IDLE, waiting for the next consume
// `dma_req` is high for the one cycle the loader sits at ld_cnt==0; the
// DMA must put rows k=0..K-1 of chunk (ld_m, ld_n, ld_k) on the bus over
// the next K cycles — the same timing a bare `start` always implied, so a
// 1×1×1 job is cycle-for-cycle the old single-tile behavior. `load_ready`
// now also stays low while chunks of the current job are still pending.
// Per C tile, the bad/corrected masks are ORed across its K-chunks (bit k =
// row k of *some* chunk), and dropped_terms sums popcount(a_bad|b_bad) per
// chunk — the OR alone can't tell "A bad at k=3 of chunk 0, B bad at k=3 of
// chunk 2" (2 terms) from "both bad at k=3 of one chunk" (1 term), the same
// ambiguity the masks were introduced to fix for scalar counts.
// All of these, plus tile_m/tile_n, latch on the same edge as done/result,
// so they stay valid until the next C tile's done.

module tensor_fsm #(
    parameter K      = 16,
    parameter TILE_W = 8,                          // width of tile counts/coords
    parameter DROP_W = TILE_W + $clog2(K) + 1      // holds up to k_tiles*K
)(
    input  wire clk, rst_n, start, a_strip_ok, b_strip_ok,
    input  wire a_ecc_corrected, b_ecc_corrected,
    input  wire [TILE_W-1:0] m_tiles, n_tiles, k_tiles,   // sampled at start
    output wire dma_req,                          // chunk (ld_m,ld_n,ld_k) rows follow
    output reg  [TILE_W-1:0] ld_m, ld_n, ld_k,    // chunk the loader is fetching
    output reg  [TILE_W-1:0] tile_m, tile_n,      // C tile in `result`, valid with done
    output reg  [DROP_W-1:0] dropped_terms,       // Σ popcount(a_bad|b_bad) over chunks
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
    reg        shadow_first, shadow_last;
    reg  [TILE_W-1:0] shadow_m, shadow_n;

    // job (multi-tile loop) state — owned by the loader
    reg        job_active;
    reg  [TILE_W-1:0] m_tiles_r, n_tiles_r, k_tiles_r;

    reg  [2:0] state, next;
    reg  [4:0] k_cnt;
    reg        rd_buf_r;

    // per-C-tile accumulation across K-chunks — owned by the compute block
    reg        cur_first, cur_last;
    reg  [TILE_W-1:0] cur_m, cur_n;
    reg  [K-1:0] acc_bad_a, acc_bad_b, acc_corr_a, acc_corr_b;
    reg  [DROP_W-1:0] acc_drop;

    function [$clog2(K):0] popcount;
        input [K-1:0] v;
        integer i;
        begin
            popcount = 0;
            for (i = 0; i < K; i = i+1) popcount = popcount + v[i];
        end
    endfunction

    // where (ld_m, ld_n, ld_k) sits in the job's iteration space — `>=`
    // rather than `==` so a count of 0 behaves as 1 instead of wrapping
    wire k_wrap      = (ld_k + 1) >= k_tiles_r;
    wire n_wrap      = (ld_n + 1) >= n_tiles_r;
    wire m_wrap      = (ld_m + 1) >= m_tiles_r;
    wire job_pending = job_active && !(k_wrap && n_wrap && m_wrap);

    wire ld_free    = (lstate == L_IDLE) && !shadow_valid;
    wire begin_job  = start && load_ready;
    wire begin_next = ld_free && job_pending;

    assign wr_buf     = wr_buf_r;
    assign rd_buf     = rd_buf_r;
    assign load_ready = ld_free && !job_pending;
    assign dma_req    = (lstate == L_LOAD) && (ld_cnt == 0);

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
            shadow_first <= 0; shadow_last <= 0; shadow_m <= 0; shadow_n <= 0;
            job_active <= 0; m_tiles_r <= 0; n_tiles_r <= 0; k_tiles_r <= 0;
            ld_m <= 0; ld_n <= 0; ld_k <= 0;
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
                    if (begin_job || begin_next) begin
                        lstate <= L_LOAD;
                        ld_cnt <= 0;
                        ld_bad_a[wr_buf_r] <= 0;
                        ld_bad_b[wr_buf_r] <= 0;
                        ld_corr_a[wr_buf_r] <= 0;
                        ld_corr_b[wr_buf_r] <= 0;
                    end
                    // chunk coordinates: reset on a new job, else step k,
                    // then n, then m (begin_job/begin_next are exclusive —
                    // load_ready requires !job_pending)
                    if (begin_job) begin
                        job_active <= 1;
                        m_tiles_r  <= m_tiles;
                        n_tiles_r  <= n_tiles;
                        k_tiles_r  <= k_tiles;
                        ld_m <= 0; ld_n <= 0; ld_k <= 0;
                    end else if (begin_next) begin
                        if (!k_wrap) ld_k <= ld_k + 1;
                        else begin
                            ld_k <= 0;
                            if (!n_wrap) ld_n <= ld_n + 1;
                            else begin
                                ld_n <= 0;
                                ld_m <= ld_m + 1;
                            end
                        end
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
                        shadow_first <= (ld_k == 0);
                        shadow_last  <= k_wrap;
                        shadow_m     <= ld_m;
                        shadow_n     <= ld_n;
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
            COMPUTE:  if (k_cnt == K)         next = cur_last ? DRAIN_ST : IDLE;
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
            cur_first<=0; cur_last<=0; cur_m<=0; cur_n<=0;
            acc_bad_a<=0; acc_bad_b<=0; acc_corr_a<=0; acc_corr_b<=0; acc_drop<=0;
            tile_m<=0; tile_n<=0; dropped_terms<=0;
        end else begin
            clear<=0; en<=0; drain<=0; done<=0;

            // swap onto the shadow chunk (consume only fires in IDLE/DONE_ST):
            // a C tile's first chunk restarts the accumulated masks/count,
            // later chunks OR/add into them
            if (consume) begin
                rd_buf_r  <= shadow_buf;
                cur_first <= shadow_first;
                cur_last  <= shadow_last;
                cur_m     <= shadow_m;
                cur_n     <= shadow_n;
                if (shadow_first) begin
                    acc_bad_a  <= shadow_bad_a;
                    acc_bad_b  <= shadow_bad_b;
                    acc_corr_a <= shadow_corr_a;
                    acc_corr_b <= shadow_corr_b;
                    acc_drop   <= popcount(shadow_bad_a | shadow_bad_b);
                end else begin
                    acc_bad_a  <= acc_bad_a  | shadow_bad_a;
                    acc_bad_b  <= acc_bad_b  | shadow_bad_b;
                    acc_corr_a <= acc_corr_a | shadow_corr_a;
                    acc_corr_b <= acc_corr_b | shadow_corr_b;
                    acc_drop   <= acc_drop + popcount(shadow_bad_a | shadow_bad_b);
                end
            end

            case (state)
                IDLE: k_cnt <= 0;

                CLEAR: begin
                    clear  <= cur_first;   // later K-chunks keep accumulating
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
                    // same edge result latches (drain is high this cycle);
                    // a consume here updates acc_* for the next tile at
                    // this same edge, so these read the finished tile's
                    done             <= 1;
                    a_bad_mask       <= acc_bad_a;
                    b_bad_mask       <= acc_bad_b;
                    a_corrected_mask <= acc_corr_a;
                    b_corrected_mask <= acc_corr_b;
                    dropped_terms    <= acc_drop;
                    tile_m           <= cur_m;
                    tile_n           <= cur_n;
                end

                default: ;
            endcase
        end
    end

`ifdef FORMAL
    // formal proof only, never simulated or synthesized: see formal/fsm_props.vh
    `include "fsm_props.vh"
`endif
endmodule
