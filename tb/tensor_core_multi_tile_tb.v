`timescale 1ns/1ps
`include "fp_test_utils.vh"
// multi-tile integration test: one `start` runs a whole M×N×K job, with the
// core requesting every K-chunk itself through dma_req + ld_m/ld_n/ld_k and a
// DMA model below answering each request. Proves:
//   1) job 1 — 32×48 C from a 48-deep K (m_tiles=2, n_tiles=3, k_tiles=3):
//      every C tile is correct, i.e. accumulators carry across K-chunks
//      (no clear between chunks) and reset between C tiles
//   2) C tiles come out in order (m outer, n inner), tagged by tile_m/tile_n,
//      and the DMA was asked for chunks in order (k innermost)
//   3) masks OR across a tile's chunks and dropped_terms is exact — incl.
//      the case the OR alone can't resolve: A bad at row 3 of chunk 0 and
//      B bad at row 3 of chunk 2 (masks look like one same-k drop, but
//      dropped_terms=2), next to the genuine same-k case (dropped_terms=1)
//   4) ECC single-bit flips inside a multi-chunk tile: corrected, flagged,
//      result unchanged
//   5) no stall: every done-to-done gap in the job is identical, whatever
//      corruption is injected
//   6) load_ready stays low for the whole job, and a `start` pulsed mid-job
//      (with a different shape) is ignored
//   7) job 2 (1×2×2), started right after job 1: shape re-latched, chunk
//      coordinates restart from 0, results correct

module tensor_core_multi_tile_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16, CODE_W=22, HFIELD=21, ACC_W=32;
    parameter TILE_W=8, DROP_W=TILE_W+$clog2(K)+1;
    parameter MT=2, NT=3, KT=3;              // job 1 shape, in tiles
    parameter MT2=1, NT2=2, KT2=2;           // job 2 shape
    localparam M=MT*ROWS, N=NT*COLS, KK=KT*K;

    reg clk, rst_n, start;
    reg [TILE_W-1:0] m_tiles, n_tiles, k_tiles;
    reg [ROWS*CODE_W-1:0] dma_a_row_enc;
    reg [COLS*CODE_W-1:0] dma_b_row_enc;
    reg [31:0] dma_a_checksum, dma_b_checksum;
    wire dma_req, done, load_ready;
    wire [TILE_W-1:0] ld_m, ld_n, ld_k, tile_m, tile_n;
    wire [K-1:0] a_bad_mask, b_bad_mask, a_corrected_mask, b_corrected_mask;
    wire [DROP_W-1:0] dropped_terms;
    wire [ROWS*COLS*ACC_W-1:0] result;

    tensor_core #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W),.CODE_W(CODE_W),
                  .ACC_W(ACC_W),.TILE_W(TILE_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .m_tiles(m_tiles), .n_tiles(n_tiles), .k_tiles(k_tiles),
        .dma_a_row_enc(dma_a_row_enc), .dma_b_row_enc(dma_b_row_enc),
        .dma_a_checksum(dma_a_checksum), .dma_b_checksum(dma_b_checksum),
        .dma_req(dma_req), .ld_m(ld_m), .ld_n(ld_n), .ld_k(ld_k),
        .done(done), .load_ready(load_ready),
        .tile_m(tile_m), .tile_n(tile_n),
        .a_bad_mask(a_bad_mask), .b_bad_mask(b_bad_mask),
        .a_corrected_mask(a_corrected_mask), .b_corrected_mask(b_corrected_mask),
        .dropped_terms(dropped_terms),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer cyc;
    always @(posedge clk) cyc <= cyc + 1;

    // small integers: every product and every 48-term sum is exact in
    // fp16/fp32, so the expected value doesn't depend on summation order
    integer A [0:M-1][0:KK-1];
    integer B [0:KK-1][0:N-1];
    integer i, j, errors;
    integer job;   // 1 or 2 — only job 1 gets corruption injected

    // matches rtl/fletcher32.v exactly
    function [31:0] fletcher32_of;
        input [COLS*DATA_W-1:0] row_in;
        integer m;
        reg [31:0] s0f, s1f;
        begin
            s0f = 0; s1f = 0;
            for (m = 0; m < COLS; m = m+1) begin
                s0f = (s0f + row_in[m*DATA_W +: DATA_W]) % 65535;
                s1f = (s1f + s0f) % 65535;
            end
            fletcher32_of = {s1f[15:0], s0f[15:0]};
        end
    endfunction

    // matches rtl/ecc_secded.v's per-element encode layout exactly
    function [CODE_W-1:0] ecc_encode_of;
        input [DATA_W-1:0] data_in;
        integer p, pw, dpos;
        reg [HFIELD:1] hfield;
        reg group_xor;
        begin
            dpos = 0;
            for (p = 1; p <= HFIELD; p = p+1) begin
                if ((p & (p-1)) != 0) begin
                    hfield[p] = data_in[dpos];
                    dpos = dpos + 1;
                end else
                    hfield[p] = 1'b0;
            end
            for (pw = 1; pw <= HFIELD; pw = pw*2) begin
                group_xor = 1'b0;
                for (p = 1; p <= HFIELD; p = p+1)
                    if ((p & pw) != 0 && p != pw) group_xor = group_xor ^ hfield[p];
                hfield[pw] = group_xor;
            end
            ecc_encode_of = {hfield, ^hfield};
        end
    endfunction

    // ── corruption plan (job 1 only), per chunk (m, n, kc) and row r ─────────
    //   tile (0,0): clean
    //   tile (0,1): A bad at kc=0 r=3, B bad at kc=2 r=3 -> masks bit 3/bit 3,
    //               dropped_terms=2 (two different global k's: 3 and 35)
    //   tile (0,2): A and B bad at kc=1 r=7             -> dropped_terms=1
    //   tile (1,0): B bad at kc=2 r=15 (last row of last chunk)
    //   tile (1,1): ECC 1-bit flip in A elem 5 at kc=1 r=4, B elem 9 at
    //               kc=0 r=9 -> corrected masks bits 4/9, nothing dropped
    //   tile (1,2): clean (masks/count must reset after corrupted tiles)
    function bad_a;
        input integer m, n, kc, r;
        bad_a = (job == 1) && ((m==0 && n==1 && kc==0 && r==3) ||
                               (m==0 && n==2 && kc==1 && r==7));
    endfunction
    function bad_b;
        input integer m, n, kc, r;
        bad_b = (job == 1) && ((m==0 && n==1 && kc==2 && r==3)  ||
                               (m==0 && n==2 && kc==1 && r==7)  ||
                               (m==1 && n==0 && kc==2 && r==15));
    endfunction
    // element index to flip one bit in, or -1
    function integer flip_a_i;
        input integer m, n, kc, r;
        flip_a_i = (job == 1 && m==1 && n==1 && kc==1 && r==4) ? 5 : -1;
    endfunction
    function integer flip_b_i;
        input integer m, n, kc, r;
        flip_b_i = (job == 1 && m==1 && n==1 && kc==0 && r==9) ? 9 : -1;
    endfunction

    // ── DMA model: on dma_req, stream chunk (ld_m, ld_n, ld_k)'s K rows on
    //    the next K cycles (row r on the bus during the r-th cycle after the
    //    edge that sampled dma_req). NBA so the DUT samples cleanly.
    integer dm, dn, dk, dcnt;
    integer req_count;
    integer req_m [0:63];
    integer req_n [0:63];
    integer req_k [0:63];

    task drive_row;
        input integer m, n, kc, r;
        integer e;
        reg [ROWS*DATA_W-1:0] a_plain;
        reg [COLS*DATA_W-1:0] b_plain;
        reg [ROWS*CODE_W-1:0] a_enc;
        reg [COLS*CODE_W-1:0] b_enc;
        begin
            for (e = 0; e < ROWS; e = e+1) begin
                a_plain[e*DATA_W +: DATA_W] = real_to_fp16(A[m*ROWS+e][kc*K+r]);
                a_enc[e*CODE_W +: CODE_W]   = ecc_encode_of(real_to_fp16(A[m*ROWS+e][kc*K+r]));
            end
            for (e = 0; e < COLS; e = e+1) begin
                b_plain[e*DATA_W +: DATA_W] = real_to_fp16(B[kc*K+r][n*COLS+e]);
                b_enc[e*CODE_W +: CODE_W]   = ecc_encode_of(real_to_fp16(B[kc*K+r][n*COLS+e]));
            end
            // 1-bit flip in one element's codeword (bit 6: a data position)
            if (flip_a_i(m,n,kc,r) >= 0) a_enc[flip_a_i(m,n,kc,r)*CODE_W + 6] = ~a_enc[flip_a_i(m,n,kc,r)*CODE_W + 6];
            if (flip_b_i(m,n,kc,r) >= 0) b_enc[flip_b_i(m,n,kc,r)*CODE_W + 6] = ~b_enc[flip_b_i(m,n,kc,r)*CODE_W + 6];
            dma_a_row_enc  <= a_enc;
            dma_b_row_enc  <= b_enc;
            // a bad strip = checksum reference that doesn't match the data
            dma_a_checksum <= fletcher32_of(a_plain) ^ (bad_a(m,n,kc,r) ? 32'h1 : 32'h0);
            dma_b_checksum <= fletcher32_of(b_plain) ^ (bad_b(m,n,kc,r) ? 32'h1 : 32'h0);
        end
    endtask

    always @(posedge clk) begin
        if (dma_req) begin
            dm = ld_m; dn = ld_n; dk = ld_k; dcnt = 0;
            req_m[req_count] = ld_m; req_n[req_count] = ld_n; req_k[req_count] = ld_k;
            req_count = req_count + 1;
        end
        if (dcnt >= 0 && dcnt < K) begin
            drive_row(dm, dn, dk, dcnt);
            dcnt = dcnt + 1;
        end
    end

    // ── output checker: one entry per C tile done ─────────────────────────────
    integer tiles_seen, exp_m, exp_n, kt_cur, nt_cur;
    integer t_done [0:15];

    task check_tile;
        integer ii, jj, kc, r, gk, exp_drop;
        reg [K-1:0] exp_ma, exp_mb, exp_ca, exp_cb;
        real c_ref;
        reg dropped;
        begin
            exp_ma = 0; exp_mb = 0; exp_ca = 0; exp_cb = 0; exp_drop = 0;
            for (kc = 0; kc < kt_cur; kc = kc+1)
                for (r = 0; r < K; r = r+1) begin
                    if (bad_a(tile_m,tile_n,kc,r)) exp_ma[r] = 1;
                    if (bad_b(tile_m,tile_n,kc,r)) exp_mb[r] = 1;
                    if (flip_a_i(tile_m,tile_n,kc,r) >= 0) exp_ca[r] = 1;
                    if (flip_b_i(tile_m,tile_n,kc,r) >= 0) exp_cb[r] = 1;
                    if (bad_a(tile_m,tile_n,kc,r) || bad_b(tile_m,tile_n,kc,r))
                        exp_drop = exp_drop + 1;
                end
            for (ii = 0; ii < ROWS; ii = ii+1)
                for (jj = 0; jj < COLS; jj = jj+1) begin
                    c_ref = 0.0;
                    for (kc = 0; kc < kt_cur; kc = kc+1)
                        for (r = 0; r < K; r = r+1) begin
                            gk = kc*K + r;
                            dropped = bad_a(tile_m,tile_n,kc,r) || bad_b(tile_m,tile_n,kc,r);
                            if (!dropped)
                                c_ref = c_ref + A[tile_m*ROWS+ii][gk] * B[gk][tile_n*COLS+jj];
                        end
                    if (result[(ii*COLS+jj)*ACC_W +: ACC_W] !== real_to_fp32(c_ref)) begin
                        if (errors < 20)
                            $display("FAIL job%0d tile(%0d,%0d) C[%0d][%0d]=%g expected=%g",
                                     job, tile_m, tile_n, ii, jj,
                                     fp32_to_real(result[(ii*COLS+jj)*ACC_W +: ACC_W]), c_ref);
                        errors = errors + 1;
                    end
                end
            if (a_bad_mask !== exp_ma || b_bad_mask !== exp_mb ||
                a_corrected_mask !== exp_ca || b_corrected_mask !== exp_cb ||
                dropped_terms !== exp_drop) begin
                $display("FAIL job%0d tile(%0d,%0d) a_bad=%b b_bad=%b a_corr=%b b_corr=%b dropped=%0d",
                         job, tile_m, tile_n, a_bad_mask, b_bad_mask,
                         a_corrected_mask, b_corrected_mask, dropped_terms);
                $display("     expected       a_bad=%b b_bad=%b a_corr=%b b_corr=%b dropped=%0d",
                         exp_ma, exp_mb, exp_ca, exp_cb, exp_drop);
                errors = errors + 1;
            end
            $display("job%0d tile(%0d,%0d) @%0d  a_bad=%b b_bad=%b a_corr=%b b_corr=%b dropped=%0d",
                     job, tile_m, tile_n, cyc, a_bad_mask, b_bad_mask,
                     a_corrected_mask, b_corrected_mask, dropped_terms);
        end
    endtask

    // done is a registered pulse; at the edge after it, result/tile_*/masks
    // still hold that tile's values (they latched with done)
    always @(posedge clk) begin
        if (done) begin
            if (tile_m !== exp_m || tile_n !== exp_n) begin
                $display("FAIL tile order: got (%0d,%0d) expected (%0d,%0d)",
                         tile_m, tile_n, exp_m, exp_n);
                errors = errors + 1;
            end
            check_tile;
            t_done[tiles_seen] = cyc;
            tiles_seen = tiles_seen + 1;
            if (exp_n + 1 < nt_cur) exp_n = exp_n + 1;
            else begin exp_n = 0; exp_m = exp_m + 1; end
        end
    end

    // load_ready must stay low from job start until its last chunk begins
    reg in_job1;
    integer ready_during_job;
    always @(posedge clk)
        if (in_job1 && load_ready) ready_during_job = ready_during_job + 1;

    integer r, mm, nn, kk, idx, delta0;

    initial begin
        $dumpfile("tensor_core_multi_tile.vcd");
        $dumpvars(0, tensor_core_multi_tile_tb);

        errors = 0; cyc = 0; dcnt = -1; req_count = 0; tiles_seen = 0;
        exp_m = 0; exp_n = 0; in_job1 = 0; ready_during_job = 0;

        for (i = 0; i < M; i = i+1)
            for (j = 0; j < KK; j = j+1)
                A[i][j] = ((i*3 + j*5) % 7) - 3;
        for (i = 0; i < KK; i = i+1)
            for (j = 0; j < N; j = j+1)
                B[i][j] = ((i*2 + j*7) % 5) - 2;

        rst_n = 0; start = 0; dma_a_row_enc = 0; dma_b_row_enc = 0;
        dma_a_checksum = 0; dma_b_checksum = 0;
        m_tiles = 0; n_tiles = 0; k_tiles = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        // ── job 1 ────────────────────────────────────────────────────────────
        job = 1; kt_cur = KT; nt_cur = NT;
        m_tiles = MT; n_tiles = NT; k_tiles = KT;
        start = 1; @(posedge clk); #1; start = 0;
        in_job1 = 1;

        // bogus mid-job start with a different shape — must be ignored. Held
        // for two chunk periods so it's sure to overlap a cycle where the
        // loader is free between chunks (a 1-cycle pulse would usually land
        // mid-LOAD and be ignored even without the job_pending guard).
        repeat(30) @(posedge clk); #1;
        m_tiles = 5; n_tiles = 5; k_tiles = 5;
        start = 1; repeat(2*(K+4)) @(posedge clk); #1; start = 0;

        // load_ready returns once the job's last chunk has begun loading
        wait (req_count == MT*NT*KT); #1;
        in_job1 = 0;
        wait (tiles_seen == MT*NT);
        @(posedge clk); #1;

        // ── job 2: back-to-back, smaller shape, no corruption ────────────────
        wait (load_ready); #1;
        job = 2; kt_cur = KT2; nt_cur = NT2; exp_m = 0; exp_n = 0;
        m_tiles = MT2; n_tiles = NT2; k_tiles = KT2;
        start = 1; @(posedge clk); #1; start = 0;
        wait (tiles_seen == MT*NT + MT2*NT2);
        repeat(5) @(posedge clk); #1;

        // ── chunk request order: k innermost, then n, then m ─────────────────
        if (req_count !== MT*NT*KT + MT2*NT2*KT2) begin
            $display("FAIL dma_req count=%0d expected=%0d", req_count, MT*NT*KT + MT2*NT2*KT2);
            errors = errors + 1;
        end
        idx = 0;
        for (mm = 0; mm < MT; mm = mm+1)
            for (nn = 0; nn < NT; nn = nn+1)
                for (kk = 0; kk < KT; kk = kk+1) begin
                    if (req_m[idx] !== mm || req_n[idx] !== nn || req_k[idx] !== kk) begin
                        $display("FAIL job1 request %0d: (%0d,%0d,%0d) expected (%0d,%0d,%0d)",
                                 idx, req_m[idx], req_n[idx], req_k[idx], mm, nn, kk);
                        errors = errors + 1;
                    end
                    idx = idx + 1;
                end
        for (mm = 0; mm < MT2; mm = mm+1)
            for (nn = 0; nn < NT2; nn = nn+1)
                for (kk = 0; kk < KT2; kk = kk+1) begin
                    if (req_m[idx] !== mm || req_n[idx] !== nn || req_k[idx] !== kk) begin
                        $display("FAIL job2 request %0d: (%0d,%0d,%0d) expected (%0d,%0d,%0d)",
                                 idx, req_m[idx], req_n[idx], req_k[idx], mm, nn, kk);
                        errors = errors + 1;
                    end
                    idx = idx + 1;
                end

        if (ready_during_job != 0) begin
            $display("FAIL load_ready high for %0d cycles mid-job", ready_during_job);
            errors = errors + 1;
        end

        // ── no stall: identical done-to-done gaps across job 1 ───────────────
        delta0 = t_done[1] - t_done[0];
        for (i = 2; i < MT*NT; i = i+1)
            if (t_done[i] - t_done[i-1] !== delta0) begin
                $display("FAIL stall: tile %0d gap=%0d, tile 1 gap=%0d",
                         i, t_done[i] - t_done[i-1], delta0);
                errors = errors + 1;
            end

        $display("────────────────────────────────────────");
        $display("job1: %0d C tiles x %0d K-chunks, done-to-done %0d cycles (%0d per chunk)",
                 MT*NT, KT, delta0, delta0 / KT);
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end

    // watchdog
    initial begin
        #200000;
        $display("FAIL timeout (tiles_seen=%0d req_count=%0d)", tiles_seen, req_count);
        $finish;
    end
endmodule
