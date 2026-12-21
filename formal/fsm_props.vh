// ── formal proof of fsm.v (tensor_fsm) ───────────────────────────────────────
// Unlike ecc_secded, this block has state, so the rules must hold on every
// clock cycle, forever, for any sequence of inputs: start at any time, any
// job shape, any strip marked bad or corrected, and reset at any moment.
//
// This file is `included at the end of tensor_fsm (fsm.v) only when the
// formal tools read it (`ifdef FORMAL), so it can see internal state;
// simulation and synthesis never see it. Beside the FSM runs a small reference
// model ("ghost" state, g_*) that independently keeps track of what the FSM
// should be doing:
//   * the job:       which chunk (m, n, k) must be requested next
//   * the loader:    which row is being written, and what each chunk's
//                    bad/corrected bits were
//   * the chunks:    loaded but not yet fully accumulated, oldest first
//                    (never more than 2, one per scratchpad bank)
//   * the C tile:    masks and dropped-term count it should report at done
// Every output is checked against that model on every cycle.
//
// What is proven (sections A-F below):
//   A  requests: one dma_req per chunk, in k-then-n-then-m order, matching
//      the job sampled at start; never a request outside a job
//   B  writes: K writes right after each dma_req, rows 0..K-1 in order, one
//      bank per chunk
//   C  banks: a write never lands in a bank holding a chunk that has not
//      finished accumulating
//   D  accumulates: exactly K per chunk, back to back, each reading row
//      0..K-1 of that chunk's bank in order; clear only before a tile's
//      first chunk
//   E  results: one done per C tile, in order, with the right tile_m/tile_n,
//      masks and dropped_terms
//   F  progress: every wait is bounded, so the FSM can't deadlock: a queued
//      chunk starts accumulating within 4 cycles, done follows a tile's last
//      accumulate within 2, the shadow bank is freed within K+3, and the next
//      request and load_ready come within 2K+6

// The rules in A-F only look at the FSM's ports. Induction also needs facts
// about internal state that tie the FSM to the model (section H); those are
// proven too, so they can't hide anything.

    localparam F_KW    = $clog2(K);
    localparam F_BOUND = 3*K + 12;           // longest legal wait, with margin

    // the solver starts from an arbitrary state, so begin in reset; after
    // that rst_n is free, and may drop at any time
    reg f_init = 1'b0;
    always @(posedge clk) f_init <= 1'b1;
    always @* if (!f_init) assume (!rst_n);

    function [TILE_W-1:0] f_at_least_1(input [TILE_W-1:0] x);
        f_at_least_1 = (x == 0) ? 1 : x;
    endfunction

    function [F_KW+1:0] f_popcount(input [K-1:0] v);
        integer i;
        begin
            f_popcount = 0;
            for (i = 0; i < K; i = i + 1) f_popcount = f_popcount + v[i];
        end
    endfunction

    // ── A: the job, and which chunk must be requested next ───────────────────
    wire              f_accept = start && load_ready;
    reg               g_req;                  // requests still to come
    reg [TILE_W-1:0]  g_mt, g_nt, g_kt;       // job shape, 0 read as 1
    reg [TILE_W-1:0]  g_m, g_n, g_k;          // next chunk to request
    wire g_k_wrap = {1'b0, g_k} + 1'b1 >= {1'b0, g_kt};
    wire g_n_wrap = {1'b0, g_n} + 1'b1 >= {1'b0, g_nt};
    wire g_m_wrap = {1'b0, g_m} + 1'b1 >= {1'b0, g_mt};

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            g_req <= 0; g_mt <= 1; g_nt <= 1; g_kt <= 1; g_m <= 0; g_n <= 0; g_k <= 0;
        end else if (f_accept) begin
            g_req <= 1;
            g_mt <= f_at_least_1(m_tiles); g_nt <= f_at_least_1(n_tiles);
            g_kt <= f_at_least_1(k_tiles);
            g_m <= 0; g_n <= 0; g_k <= 0;
        end else if (dma_req) begin
            g_k <= g_k_wrap ? 0 : g_k + 1'b1;
            if (g_k_wrap) begin
                g_n <= g_n_wrap ? 0 : g_n + 1'b1;
                if (g_n_wrap) begin
                    g_m <= g_m + 1'b1;
                    if (g_m_wrap) g_req <= 0;
                end
            end
        end

    always @* if (rst_n) begin
        if (f_accept) a_no_overlap: assert (!g_req && !dma_req);
        if (dma_req) begin
            a_in_job: assert (g_req);
            a_order:  assert (ld_m == g_m && ld_n == g_n && ld_k == g_k);
        end
    end

    // ── B: K writes after each dma_req, rows 0..K-1, one bank ────────────────
    reg [F_KW:0]      g_wpos;                 // 1..K: row g_wpos-1 is due now
    reg               g_wbuf;
    reg [TILE_W-1:0]  c_m, c_n;               // the chunk being written
    reg               c_first, c_last;
    reg [K-1:0]       c_bad_a, c_bad_b, c_corr_a, c_corr_b;

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            g_wpos <= 0; g_wbuf <= 0; c_m <= 0; c_n <= 0; c_first <= 0; c_last <= 0;
            c_bad_a <= 0; c_bad_b <= 0; c_corr_a <= 0; c_corr_b <= 0;
        end else begin
            if (dma_req) begin
                g_wpos <= 1;
                c_m <= ld_m; c_n <= ld_n;
                c_first <= (ld_k == 0); c_last <= g_k_wrap;
                c_bad_a <= 0; c_bad_b <= 0; c_corr_a <= 0; c_corr_b <= 0;
            end else
                g_wpos <= (g_wpos != 0 && g_wpos < K) ? g_wpos + 1'b1 : 0;
            if (we_a) begin
                if (g_wpos == 1) g_wbuf <= wr_buf;
                c_bad_a[dma_k]  <= !a_strip_ok;      c_bad_b[dma_k]  <= !b_strip_ok;
                c_corr_a[dma_k] <= a_ecc_corrected;  c_corr_b[dma_k] <= b_ecc_corrected;
            end
        end

    always @* if (rst_n) begin
        b_rows: assert (we_a == (g_wpos != 0));
        b_both: assert (we_b == we_a);
        if (we_a) begin
            b_row_order: assert (dma_k == g_wpos - 1'b1);
            if (g_wpos != 1) b_one_bank: assert (wr_buf == g_wbuf);
        end
        if (dma_req) b_no_overlap: assert (g_wpos == 0);
    end

    // ── the chunks that are loaded and not yet fully accumulated ─────────────
    // A chunk joins on its last write and leaves on its last accumulate.
    localparam F_EW = 3 + 2*TILE_W + 4*K;
    // every field sized explicitly: a bare 0 in a concatenation is 32 bits
    wire [K-1:0]      f_row  = {{(K-1){1'b0}}, 1'b1} << dma_k;
    wire [K-1:0]      f_none = {K{1'b0}};
    // the last row's bit is set or cleared (not ORed in), like the FSM does
    wire [F_EW-1:0]   f_incoming = {g_wbuf, c_first, c_last, c_m, c_n,
                                    c_bad_a  & ~f_row | (a_strip_ok      ? f_none : f_row),
                                    c_bad_b  & ~f_row | (b_strip_ok      ? f_none : f_row),
                                    c_corr_a & ~f_row | (a_ecc_corrected ? f_row : f_none),
                                    c_corr_b & ~f_row | (b_ecc_corrected ? f_row : f_none)};
    reg  [F_EW-1:0]   q0, q1;                 // q0 is the oldest
    reg  [1:0]        g_q;                    // how many

    wire              h_buf, h_first, h_last;
    wire [TILE_W-1:0] h_m, h_n;
    wire [K-1:0]      h_bad_a, h_bad_b, h_corr_a, h_corr_b;
    assign {h_buf, h_first, h_last, h_m, h_n, h_bad_a, h_bad_b, h_corr_a, h_corr_b} = q0;

    reg  [F_KW:0]     g_en;                   // accumulates done on q0
    wire f_push = we_a && g_wpos == K;
    wire f_pop  = en && g_en == K - 1;

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            q0 <= 0; q1 <= 0; g_q <= 0; g_en <= 0;
        end else begin
            g_en <= f_pop ? 0 : g_en + en;
            case ({f_push, f_pop})
                2'b10: begin
                    if (g_q == 0) q0 <= f_incoming; else q1 <= f_incoming;
                    g_q <= g_q + 1'b1;
                end
                2'b01: begin q0 <= q1; g_q <= g_q - 1'b1; end
                2'b11: if (g_q == 1) q0 <= f_incoming;
                       else begin q0 <= q1; q1 <= f_incoming; end
                default: ;
            endcase
        end

    // ── C: banks ─────────────────────────────────────────────────────────────
    always @* if (rst_n) begin
        c_at_most_2: assert (g_q <= 2);
        if (we_a) begin
            if (g_q >= 1) c_not_q0: assert (wr_buf != h_buf);
            if (g_q == 2) c_not_q1: assert (wr_buf != q1[F_EW-1]);
        end
    end

    // ── D: accumulates ───────────────────────────────────────────────────────
    // The scratchpad read is registered: the data accumulated on an en cycle
    // was addressed by k_step and rd_buf one cycle earlier.
    reg            p_rd_buf, p_drain, g_cleared;
    reg [F_KW-1:0] p_k_step;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            p_rd_buf <= 0; p_k_step <= 0; p_drain <= 0; g_cleared <= 0;
        end else begin
            p_rd_buf <= rd_buf; p_k_step <= k_step; p_drain <= drain;
            g_cleared <= f_pop ? 0 : (g_cleared | clear);
        end

    always @* if (rst_n) begin
        if (en) begin
            d_has_chunk: assert (g_q != 0);
            d_its_bank:  assert (p_rd_buf == h_buf);
            d_row_order: assert (p_k_step == g_en[F_KW-1:0]);
            if (g_en == 0 && h_first) d_cleared_first: assert (g_cleared);
        end
        if (g_en != 0) d_back_to_back: assert (en);
        if (clear) d_clear_only_first: assert (!en && g_en == 0 && g_q != 0 && h_first);
    end

    // ── E: one done per C tile, with the right tags, masks and count ─────────
    reg [K-1:0]       t_bad_a, t_bad_b, t_corr_a, t_corr_b;   // tile so far
    reg [DROP_W-1:0]  t_drop;
    reg               g_done_due;
    reg [TILE_W-1:0]  e_m, e_n;                               // expected at done
    reg [K-1:0]       e_bad_a, e_bad_b, e_corr_a, e_corr_b;
    reg [DROP_W-1:0]  e_drop;

    wire [K-1:0]      n_bad_a  = h_first ? h_bad_a  : t_bad_a  | h_bad_a;
    wire [K-1:0]      n_bad_b  = h_first ? h_bad_b  : t_bad_b  | h_bad_b;
    wire [K-1:0]      n_corr_a = h_first ? h_corr_a : t_corr_a | h_corr_a;
    wire [K-1:0]      n_corr_b = h_first ? h_corr_b : t_corr_b | h_corr_b;
    wire [DROP_W-1:0] n_drop   = (h_first ? {DROP_W{1'b0}} : t_drop) + f_popcount(h_bad_a | h_bad_b);

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            t_bad_a <= 0; t_bad_b <= 0; t_corr_a <= 0; t_corr_b <= 0; t_drop <= 0;
            g_done_due <= 0; e_m <= 0; e_n <= 0;
            e_bad_a <= 0; e_bad_b <= 0; e_corr_a <= 0; e_corr_b <= 0; e_drop <= 0;
        end else begin
            if (done) g_done_due <= 0;
            if (f_pop) begin
                t_bad_a <= n_bad_a; t_bad_b <= n_bad_b;
                t_corr_a <= n_corr_a; t_corr_b <= n_corr_b; t_drop <= n_drop;
                if (h_last) begin
                    g_done_due <= 1;
                    e_m <= h_m; e_n <= h_n; e_drop <= n_drop;
                    e_bad_a <= n_bad_a; e_bad_b <= n_bad_b;
                    e_corr_a <= n_corr_a; e_corr_b <= n_corr_b;
                end
            end
        end

    always @* if (rst_n) begin
        if (f_pop && h_last) e_one_at_a_time: assert (!g_done_due || done);
        if (drain) e_drain_before_done: assert (g_done_due);
        if (done) begin
            e_due:       assert (g_done_due && p_drain);
            e_tile:      assert (tile_m == e_m && tile_n == e_n);
            e_masks:     assert (a_bad_mask == e_bad_a && b_bad_mask == e_bad_b);
            e_corrected: assert (a_corrected_mask == e_corr_a && b_corrected_mask == e_corr_b);
            e_dropped:   assert (dropped_terms == e_drop);
        end
    end

    // ── F: nothing waits forever ─────────────────────────────────────────────
    // Each w_* counts how long something has been waiting.
    reg [7:0] w_req, w_acc, w_done, w_ready, w_shadow;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            w_req <= 0; w_acc <= 0; w_done <= 0; w_ready <= 0; w_shadow <= 0;
        end else begin
            w_req    <= (g_req && !dma_req)     ? w_req + 1'b1    : 0;  // next request
            w_acc    <= (g_q != 0 && !en)       ? w_acc + 1'b1    : 0;  // queued chunk
            w_done   <= (g_done_due && !done)   ? w_done + 1'b1   : 0;  // finished tile
            w_ready  <= (!g_req && !load_ready) ? w_ready + 1'b1  : 0;  // job fully requested
            w_shadow <= shadow_valid            ? w_shadow + 1'b1 : 0;  // full shadow bank
        end

    always @* if (rst_n) begin
        f_accumulate: assert (w_acc   <= 4);
        f_done:       assert (w_done  <= 2);
        f_request:    assert (w_req   <= 2*K + 6);
        f_ready:      assert (w_ready <= 2*K + 6);
        if (shadow_valid) f_shadow: assert (w_shadow <= K + 3);
    end

    // ── G: covers, to show the interesting cases are reachable ───────────────
    always @* if (rst_n) begin
        // a 1x2x2 job: its second tile comes out, with terms dropped
        cover (done && tile_n == 1 && g_nt == 2 && g_kt == 2 && dropped_terms > 1);
        // drops in two different chunks of one tile on the same row
        cover (done && g_kt == 2 && a_bad_mask == b_bad_mask && a_bad_mask != 0
               && dropped_terms == 2);
        // loading the next chunk while this one accumulates (double buffering)
        cover (we_a && en);
        // a new job accepted while the previous one is still accumulating
        cover (f_accept && g_q != 0);
    end

    // Not a cover, but worth knowing: "a finished chunk waits in the shadow
    // bank while another accumulates" (g_q == 2) is unreachable. The next
    // chunk's load starts 2 cycles after consume and takes K+2, so it always
    // finishes 2 cycles after accumulation does. That is the chunk-throughput
    // gap (K+4 cycles per K accumulates) in README's Known issues.

    // ── H: internal facts that make induction work ───────────────────────────
    // An induction step starts from ANY state where the rules held for a few
    // cycles, including states reset can never reach. These pin the FSM's
    // registers to the model so such states are ruled out. Each is proven
    // like every other assert.
    wire f_comp = (state == CLEAR || state == PRIME || state == COMPUTE);
    wire f_pend = (lstate == L_LOAD && ld_cnt == K + 1);
    wire [TILE_W-1:0] f_nk = k_wrap ? 0 : ld_k + 1'b1;
    wire [TILE_W-1:0] f_nn = !k_wrap ? ld_n : n_wrap ? 0 : ld_n + 1'b1;
    wire [TILE_W-1:0] f_nm = (k_wrap && n_wrap) ? ld_m + 1'b1 : ld_m;
    wire [F_EW-1:0] f_shadow_e = {shadow_buf, shadow_first, shadow_last, shadow_m, shadow_n,
                                shadow_bad_a, shadow_bad_b, shadow_corr_a, shadow_corr_b};
    wire [F_EW-1:0] f_loaded = {wr_buf_r, ld_k == 0, k_wrap, ld_m, ld_n,
                                ld_bad_a[wr_buf_r], ld_bad_b[wr_buf_r],
                                ld_corr_a[wr_buf_r], ld_corr_b[wr_buf_r]};

    // cycles until a full shadow bank is taken (consume), and until the next
    // accumulate when a chunk is queued, from the compute state
    wire [7:0] f_rem_consume =
        (state == CLEAR)    ? K + 2 + cur_last :
        (state == PRIME)    ? K + 1 + cur_last :
        (state == COMPUTE)  ? K - k_cnt + 1 + cur_last :
        (state == DRAIN_ST) ? 1 : 0;
    wire [7:0] f_rem_en =
        (state == COMPUTE)  ? 0 :
        (state == PRIME)    ? 1 :
        (state == CLEAR)    ? 2 :
        (state == DRAIN_ST) ? 4 :
        shadow_valid        ? 3 : 4;

`ifndef FSM_NO_HELPERS
    always @* if (rst_n) begin
        h_state:   assert (state <= DONE_ST);
        h_shape:   assert (g_mt == f_at_least_1(m_tiles_r) && g_nt == f_at_least_1(n_tiles_r)
                           && g_kt == f_at_least_1(k_tiles_r));
        h_range:   assert (ld_m < g_mt && ld_n < g_nt && ld_k < g_kt);
        // loader
        if (lstate == L_LOAD) h_ld_cnt: assert (ld_cnt <= K + 1);
        h_wpos:    assert (g_wpos == ((lstate == L_LOAD && ld_cnt != 0 && ld_cnt <= K) ? ld_cnt : 0));
        if (lstate == L_LOAD && ld_cnt == 0) h_req_now: assert (g_req && g_m == ld_m && g_n == ld_n && g_k == ld_k);
        else begin
            h_pending: assert (g_req == job_pending);
            if (g_req) h_next: assert (g_m == f_nm && g_n == f_nn && g_k == f_nk);
        end
        if (lstate == L_LOAD && ld_cnt != 0) begin
            h_chunk: assert (c_first == (ld_k == 0) && c_last == k_wrap && c_m == ld_m && c_n == ld_n);
            h_bits:  assert (c_bad_a == ld_bad_a[wr_buf_r] && c_bad_b == ld_bad_b[wr_buf_r]
                             && c_corr_a == ld_corr_a[wr_buf_r] && c_corr_b == ld_corr_b[wr_buf_r]);
            if (ld_cnt >= 2) h_wbuf: assert (g_wbuf == wr_buf_r);
        end
        if (shadow_valid) h_shadow_idle: assert (lstate == L_IDLE);
        // chunks held: one being accumulated, one waiting in the shadow bank,
        // or one whose last row was just written
        h_count:   assert (g_q == f_comp + shadow_valid + f_pend);
        if (f_comp) begin
            h_q0:     assert (h_buf == rd_buf_r && h_first == cur_first && h_last == cur_last
                              && h_m == cur_m && h_n == cur_n);
            h_tile:   assert (acc_bad_a == n_bad_a && acc_bad_b == n_bad_b && acc_corr_a == n_corr_a
                              && acc_corr_b == n_corr_b && acc_drop == n_drop);
            if (shadow_valid) h_q1s: assert (q1 == f_shadow_e);
            if (f_pend)       h_q1p: assert (q1 == f_loaded);
            // the loader's bank is the other one, unless it has already moved
            // past a chunk waiting in the shadow bank
            h_banks: assert ((wr_buf_r != rd_buf_r) == !shadow_valid);
            if (shadow_valid) h_banks2: assert (shadow_buf != rd_buf_r);
        end else begin
            if (shadow_valid) h_q0s: assert (q0 == f_shadow_e);
            if (f_pend)       h_q0p: assert (q0 == f_loaded);
            h_tile_done: assert (acc_bad_a == t_bad_a && acc_bad_b == t_bad_b && acc_corr_a == t_corr_a
                                 && acc_corr_b == t_corr_b && acc_drop == t_drop);
        end
        if (shadow_valid) h_shadow_buf: assert (shadow_buf != wr_buf_r);
        // compute
        h_en:      assert (en == (state == COMPUTE));
        if (state == COMPUTE) begin
            h_k_cnt:  assert (k_cnt >= 1 && k_cnt <= K && g_en == k_cnt - 1);
            h_k_step: assert (k_step == k_cnt[F_KW-1:0] && p_k_step == g_en[F_KW-1:0]);
            h_rd:     assert (p_rd_buf == rd_buf_r);
            h_clr:    assert (g_cleared == cur_first);
        end else h_g_en: assert (g_en == 0);
        if (state == PRIME) h_prime: assert (k_step == 0 && p_rd_buf == rd_buf_r);
        if (state != COMPUTE) h_not_cleared: assert (!g_cleared);
        h_clear:   assert (clear == (state == PRIME && cur_first));
        h_drain:   assert (drain == (state == DONE_ST));
        h_p_drain: assert (p_drain == done);
        h_due:     assert (g_done_due == (state == DRAIN_ST || state == DONE_ST || done));
        if (done) h_done_st: assert (state == IDLE || state == CLEAR);
        // waits: already waited + still to go <= the bound ("still to go" read
        // off the state), so a wait can never run past its bound
        if (shadow_valid) h_w_shadow: assert (w_shadow + f_rem_consume <= K + 3);
        if (g_q == 0) h_w_acc0: assert (w_acc == 0);
        else          h_w_acc:  assert (w_acc + f_rem_en <= 4);
        h_w_done:  assert (w_done == ((state == DONE_ST) ? 1 : done ? 2 : 0));
        if (lstate == L_LOAD && ld_cnt != 0) begin
            if (g_req) h_w_req_ld:   assert (w_req   == ld_cnt - 1);
            else       h_w_ready_ld: assert (w_ready == ld_cnt - 1);
        end
        if (lstate == L_LOAD && ld_cnt == 0) h_w_req_0: assert (w_req <= 2*K + 6);
        if (lstate == L_IDLE && shadow_valid) begin
            if (g_req) h_w_req_idle:   assert (w_req   == K + 1 + w_shadow);
            else       h_w_ready_idle: assert (w_ready == K + 1 + w_shadow);
        end
        if (state == DRAIN_ST || state == DONE_ST) begin
            h_last_st: assert (cur_last);
            h_expect:  assert (e_m == cur_m && e_n == cur_n && e_bad_a == acc_bad_a
                               && e_bad_b == acc_bad_b && e_corr_a == acc_corr_a
                               && e_corr_b == acc_corr_b && e_drop == acc_drop);
        end
    end
`endif
