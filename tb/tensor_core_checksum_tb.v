`timescale 1ns/1ps
`include "fp_test_utils.vh"
// checksum integration test: six tiles run back-to-back (single-buffered,
// waiting for done between each), each with a different corruption pattern.
// B=identity throughout, so dropping any one k-term always zeros exactly one
// column of C (A[i][k]*B[k][j] is only nonzero when j==k) — this lets every
// case share the same "zero out column BAD_K" reference formula.
//
//   tile1: B-strip corrupted at k=5           -> a_bad_mask=0,      b_bad_mask=1<<5
//   tile2: A-strip corrupted at k=8           -> a_bad_mask=1<<8,   b_bad_mask=0
//   tile3: BOTH A and B corrupted at k=10     -> a_bad_mask=1<<10,  b_bad_mask=1<<10,
//          but the k=10 term is still dropped exactly once (not double-dropped,
//          not stalled) — result is identical to a single-fault drop at k=10
//   tile4: fully clean                        -> both masks 0
//   tile5: A bad at k=3, B bad at k=12 (DIFFERENT k's) -> a_bad_mask=1<<3,
//          b_bad_mask=1<<12, popcount(a|b)=2 — this is the case scalar
//          counts couldn't disambiguate from tile3 (both gave count=1/1);
//          masks resolve it exactly: 2 distinct dropped terms here vs 1 there
//   tile6: B-strip corrupted at k=15 (the LAST k) — regression test for a
//          real bug caught during development: gating the mask write on raw
//          ld_cnt instead of the registered we_a/dma_k silently never
//          checked k=K-1 at all. This tile specifically proves that's fixed.
//
// All six also prove no stall/retry: every tile takes the same number of
// cycles regardless of corruption, and tile4 proves the per-buffer masks
// reset cleanly after three consecutive corrupted tiles.

module tensor_core_checksum_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16, CODE_W=22, HFIELD=21, ACC_W=32;

    reg clk, rst_n, start;
    reg [ROWS*DATA_W-1:0] dma_a_row;       // plain, used only to compute dma_a_checksum
    reg [COLS*DATA_W-1:0] dma_b_row;
    reg [ROWS*CODE_W-1:0] dma_a_row_enc;   // ECC-encoded, drives the dut
    reg [COLS*CODE_W-1:0] dma_b_row_enc;
    reg [31:0] dma_a_checksum, dma_b_checksum;
    wire done;
    wire [K-1:0] a_bad_mask, b_bad_mask;
    wire [K-1:0] a_corrected_mask, b_corrected_mask;
    wire [ROWS*COLS*ACC_W-1:0] result;

    tensor_core #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W),.CODE_W(CODE_W),.ACC_W(ACC_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .m_tiles(8'd1), .n_tiles(8'd1), .k_tiles(8'd1),
        .dma_a_row_enc(dma_a_row_enc), .dma_b_row_enc(dma_b_row_enc),
        .dma_a_checksum(dma_a_checksum), .dma_b_checksum(dma_b_checksum),
        .done(done), .a_bad_mask(a_bad_mask), .b_bad_mask(b_bad_mask),
        .a_corrected_mask(a_corrected_mask), .b_corrected_mask(b_corrected_mask),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer cyc;
    always @(posedge clk) cyc <= cyc + 1;

    integer A [0:15][0:15];
    integer B [0:15][0:15];
    real    C_ref [0:15][0:15];      // full, uncorrupted reference
    real    C_drop5 [0:15][0:15];    // column 5 zeroed   (tile1)
    real    C_drop8 [0:15][0:15];    // column 8 zeroed   (tile2)
    real    C_drop10 [0:15][0:15];   // column 10 zeroed  (tile3)
    real    C_drop3_12 [0:15][0:15]; // columns 3 AND 12 zeroed (tile5)
    real    C_drop15 [0:15][0:15];   // column 15 zeroed  (tile6)
    integer i, j, k, errors;
    integer t_start1, t_done1, t_start2, t_done2, t_start3, t_done3;
    integer t_start4, t_done4, t_start5, t_done5, t_start6, t_done6;
    reg [K-1:0] ma1, mb1, ma2, mb2, ma3, mb3, ma4, mb4, ma5, mb5, ma6, mb6;

    function [ACC_W-1:0] get_c;
        input integer ii, jj;
        get_c = result[(ii*COLS+jj)*ACC_W +: ACC_W];
    endfunction

    function integer popcount;
        input [K-1:0] v;
        integer b;
        begin
            popcount = 0;
            for (b = 0; b < K; b = b+1)
                popcount = popcount + v[b];
        end
    endfunction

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

    // matches rtl/ecc_secded.v's per-element encode layout exactly — used to
    // build the ECC-encoded bus for every clean element in this regression test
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

    initial begin
        $dumpfile("tensor_core_checksum.vcd");
        $dumpvars(0, tensor_core_checksum_tb);

        errors = 0; cyc = 0;

        // A[i][j]=i+1, B=identity -> C=A (same vectors as tensor_core_tb.v)
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                A[i][j] = i + 1;
                B[i][j] = (i == j) ? 1 : 0;
            end
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                C_ref[i][j] = 0.0;
                for (k = 0; k < K; k = k+1)
                    C_ref[i][j] = C_ref[i][j] + A[i][k] * B[k][j];
                // B is identity, so A[i][BAD_K]*B[BAD_K][j] is only nonzero
                // when j==BAD_K — dropping any single k just zeros that column
                C_drop5[i][j]    = C_ref[i][j] - A[i][5]  * B[5][j];
                C_drop8[i][j]    = C_ref[i][j] - A[i][8]  * B[8][j];
                C_drop10[i][j]   = C_ref[i][j] - A[i][10] * B[10][j];
                C_drop3_12[i][j] = C_ref[i][j] - A[i][3]  * B[3][j] - A[i][12] * B[12][j];
                C_drop15[i][j]   = C_ref[i][j] - A[i][15] * B[15][j];
            end

        rst_n = 0; start = 0; dma_a_row_enc = 0; dma_b_row_enc = 0;
        dma_a_checksum = 0; dma_b_checksum = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        // ── tile1: B-strip corrupted at k=5 ──────────────────────────────────
        t_start1 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;   // settle cycle, same as tensor_core_tb.v

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][k]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[k][j]));
            end
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = (k == 5) ? (fletcher32_of(dma_b_row) ^ 32'h1) : fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done1 = cyc;
        ma1 = a_bad_mask; mb1 = b_bad_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_drop5[i][j])) begin
                    $display("FAIL tile1 C[%0d][%0d]=%g expected=%g (B bad k=5)",
                             i, j, fp32_to_real(get_c(i,j)), C_drop5[i][j]);
                    errors = errors + 1;
                end
        if (ma1 !== 0) begin $display("FAIL tile1 a_bad_mask=%b expected=0", ma1); errors=errors+1; end
        if (mb1 !== (16'h1 << 5)) begin $display("FAIL tile1 b_bad_mask=%b expected=%b", mb1, 16'h1<<5); errors=errors+1; end
        @(posedge clk); #1;   // step past the 1-cycle done pulse

        // ── tile2: A-strip corrupted at k=8 ──────────────────────────────────
        t_start2 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][k]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[k][j]));
            end
            dma_a_checksum = (k == 8) ? (fletcher32_of(dma_a_row) ^ 32'h1) : fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done2 = cyc;
        ma2 = a_bad_mask; mb2 = b_bad_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_drop8[i][j])) begin
                    $display("FAIL tile2 C[%0d][%0d]=%g expected=%g (A bad k=8)",
                             i, j, fp32_to_real(get_c(i,j)), C_drop8[i][j]);
                    errors = errors + 1;
                end
        if (ma2 !== (16'h1 << 8)) begin $display("FAIL tile2 a_bad_mask=%b expected=%b", ma2, 16'h1<<8); errors=errors+1; end
        if (mb2 !== 0) begin $display("FAIL tile2 b_bad_mask=%b expected=0", mb2); errors=errors+1; end
        @(posedge clk); #1;

        // ── tile3: BOTH A and B corrupted at the SAME k=10 ───────────────────
        t_start3 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][k]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[k][j]));
            end
            dma_a_checksum = (k == 10) ? (fletcher32_of(dma_a_row) ^ 32'h1) : fletcher32_of(dma_a_row);
            dma_b_checksum = (k == 10) ? (fletcher32_of(dma_b_row) ^ 32'h1) : fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done3 = cyc;
        ma3 = a_bad_mask; mb3 = b_bad_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_drop10[i][j])) begin
                    $display("FAIL tile3 C[%0d][%0d]=%g expected=%g (A+B both bad k=10, dropped once)",
                             i, j, fp32_to_real(get_c(i,j)), C_drop10[i][j]);
                    errors = errors + 1;
                end
        if (ma3 !== (16'h1 << 10)) begin $display("FAIL tile3 a_bad_mask=%b expected=%b", ma3, 16'h1<<10); errors=errors+1; end
        if (mb3 !== (16'h1 << 10)) begin $display("FAIL tile3 b_bad_mask=%b expected=%b", mb3, 16'h1<<10); errors=errors+1; end
        if (popcount(ma3 | mb3) !== 1) begin
            $display("FAIL tile3 popcount(a|b)=%0d expected=1 (same k dropped once)", popcount(ma3|mb3));
            errors = errors + 1;
        end
        @(posedge clk); #1;

        // ── tile4: fully clean — proves masks reset after 3 corrupted
        //    tiles in a row and corruption doesn't bleed forward ─────────────
        t_start4 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][k]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[k][j]));
            end
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done4 = cyc;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL tile4 C[%0d][%0d]=%g expected=%g", i, j, fp32_to_real(get_c(i,j)), C_ref[i][j]);
                    errors = errors + 1;
                end
        ma4 = a_bad_mask; mb4 = b_bad_mask;
        if (ma4 !== 0) begin $display("FAIL tile4 a_bad_mask=%b expected=0", ma4); errors=errors+1; end
        if (mb4 !== 0) begin $display("FAIL tile4 b_bad_mask=%b expected=0", mb4); errors=errors+1; end
        @(posedge clk); #1;

        // ── tile5: A bad at k=3, B bad at k=12 (DIFFERENT k's) — the case
        //    scalar counts could not tell apart from tile3 ───────────────────
        t_start5 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][k]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[k][j]));
            end
            dma_a_checksum = (k == 3)  ? (fletcher32_of(dma_a_row) ^ 32'h1) : fletcher32_of(dma_a_row);
            dma_b_checksum = (k == 12) ? (fletcher32_of(dma_b_row) ^ 32'h1) : fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done5 = cyc;
        ma5 = a_bad_mask; mb5 = b_bad_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_drop3_12[i][j])) begin
                    $display("FAIL tile5 C[%0d][%0d]=%g expected=%g (A bad k=3, B bad k=12)",
                             i, j, fp32_to_real(get_c(i,j)), C_drop3_12[i][j]);
                    errors = errors + 1;
                end
        if (ma5 !== (16'h1 << 3)) begin $display("FAIL tile5 a_bad_mask=%b expected=%b", ma5, 16'h1<<3); errors=errors+1; end
        if (mb5 !== (16'h1 << 12)) begin $display("FAIL tile5 b_bad_mask=%b expected=%b", mb5, 16'h1<<12); errors=errors+1; end
        if (popcount(ma5 | mb5) !== 2) begin
            $display("FAIL tile5 popcount(a|b)=%0d expected=2 (2 DIFFERENT k's dropped) — disambiguation broken",
                      popcount(ma5|mb5));
            errors = errors + 1;
        end
        @(posedge clk); #1;

        // ── tile6: B-strip corrupted at k=15 (the LAST k) — regression test
        //    for the ld_cnt-vs-we_a/dma_k timing bug found during development
        //    (raw ld_cnt gating silently never checked k=K-1) ────────────────
        t_start6 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][k]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[k][j]));
            end
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = (k == 15) ? (fletcher32_of(dma_b_row) ^ 32'h1) : fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done6 = cyc;
        ma6 = a_bad_mask; mb6 = b_bad_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_drop15[i][j])) begin
                    $display("FAIL tile6 C[%0d][%0d]=%g expected=%g (B bad k=15, last k)",
                             i, j, fp32_to_real(get_c(i,j)), C_drop15[i][j]);
                    errors = errors + 1;
                end
        if (ma6 !== 0) begin $display("FAIL tile6 a_bad_mask=%b expected=0", ma6); errors=errors+1; end
        if (mb6 !== (16'h1 << 15)) begin $display("FAIL tile6 b_bad_mask=%b expected=%b", mb6, 16'h1<<15); errors=errors+1; end

        // none of the six tiles ever flipped a data bit (only the trusted
        // checksum reference), so ECC should never report a correction here
        if (a_corrected_mask !== 0) begin
            $display("FAIL a_corrected_mask=%b expected=0 (no bit-level corruption injected)", a_corrected_mask);
            errors = errors + 1;
        end
        if (b_corrected_mask !== 0) begin
            $display("FAIL b_corrected_mask=%b expected=0 (no bit-level corruption injected)", b_corrected_mask);
            errors = errors + 1;
        end

        $display("────────────────────────────────────────");
        $display("tile1 (B bad k=5)       latency=%0d  a_mask=%b b_mask=%b", t_done1-t_start1, ma1, mb1);
        $display("tile2 (A bad k=8)       latency=%0d  a_mask=%b b_mask=%b", t_done2-t_start2, ma2, mb2);
        $display("tile3 (A+B bad k=10)    latency=%0d  a_mask=%b b_mask=%b", t_done3-t_start3, ma3, mb3);
        $display("tile4 (clean)           latency=%0d  a_mask=%b b_mask=%b", t_done4-t_start4, ma4, mb4);
        $display("tile5 (A@3, B@12)       latency=%0d  a_mask=%b b_mask=%b", t_done5-t_start5, ma5, mb5);
        $display("tile6 (B bad k=15,last) latency=%0d  a_mask=%b b_mask=%b", t_done6-t_start6, ma6, mb6);
        if ((t_done1-t_start1) !== (t_done4-t_start4) ||
            (t_done2-t_start2) !== (t_done4-t_start4) ||
            (t_done3-t_start3) !== (t_done4-t_start4) ||
            (t_done5-t_start5) !== (t_done4-t_start4) ||
            (t_done6-t_start6) !== (t_done4-t_start4)) begin
            $display("FAIL: a corrupted tile took a different number of cycles — stall/retry detected");
            errors = errors + 1;
        end else
            $display("no stall on any corruption pattern CONFIRMED: all six tiles took identical latency");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
