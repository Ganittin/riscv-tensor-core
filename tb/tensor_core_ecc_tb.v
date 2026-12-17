`timescale 1ns/1ps
`include "fp_test_utils.vh"
// ECC integration test: five tiles run back-to-back (single-buffered,
// waiting for done between each), each exercising a different bit-error
// pattern injected directly into the ECC-encoded DMA bus (not the checksum
// reference, unlike tensor_core_checksum_tb.v — this file proves the
// correction path itself, not the drop path).
//
//   tile1: fully clean                                -> all masks 0
//   tile2: single-bit flip, one A element at k=6       -> corrected in-flight,
//          result UNCHANGED (nothing dropped), a_corrected_mask=1<<6
//   tile3: single-bit flip, one B element at k=11      -> mirrored, b_corrected_mask=1<<11
//   tile4: two-bit flip within the SAME A element at k=7 -> uncorrectable,
//          falls through to the existing drop path, a_bad_mask=1<<7,
//          a_corrected_mask=0, column 7 zeroed (B=identity)
//   tile5: two SEPARATE single-bit flips in two DIFFERENT A elements, same
//          k=13, same transfer -> both corrected independently,
//          a_bad_mask=0, a_corrected_mask=1<<13, result UNCHANGED — this is
//          exactly the scenario whole-row ECC coding would have failed
//          (2 total errors in one 256-bit transfer, but each is a lone
//          single-bit error within its own element)
//
// All five also prove no stall/retry: every tile takes the same number of
// cycles regardless of correction/drop pattern.

module tensor_core_ecc_tb;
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
    real    C_ref [0:15][0:15];    // full, uncorrupted reference
    real    C_drop7 [0:15][0:15];  // column 7 zeroed (tile4, uncorrectable drop)
    integer i, j, k, errors;
    integer t_start1, t_done1, t_start2, t_done2, t_start3, t_done3;
    integer t_start4, t_done4, t_start5, t_done5;
    reg [K-1:0] ma1, mb1, ma2, mb2, ma3, mb3, ma4, mb4, ma5, mb5;
    reg [K-1:0] ca1, cb1, ca2, cb2, ca3, cb3, ca4, cb4, ca5, cb5;

    function [ACC_W-1:0] get_c;
        input integer ii, jj;
        get_c = result[(ii*COLS+jj)*ACC_W +: ACC_W];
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

    // builds one cycle's worth of ECC-encoded A/B rows for k, plus the
    // plain rows used only to compute the trusted checksum reference
    task build_row;
        input integer kk;
        begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][kk]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][kk]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[kk][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[kk][j]));
            end
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
        end
    endtask

    initial begin
        $dumpfile("tensor_core_ecc.vcd");
        $dumpvars(0, tensor_core_ecc_tb);

        errors = 0; cyc = 0;

        // A[i][j]=i+1, B=identity -> C=A (same vectors as the other integration tbs)
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                A[i][j] = i + 1;
                B[i][j] = (i == j) ? 1 : 0;
            end
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                C_ref[i][j]   = 0.0;
                for (k = 0; k < K; k = k+1)
                    C_ref[i][j] = C_ref[i][j] + A[i][k] * B[k][j];
                // B is identity, so dropping k=7 just zeros column 7
                C_drop7[i][j] = C_ref[i][j] - A[i][7] * B[7][j];
            end

        rst_n = 0; start = 0; dma_a_row_enc = 0; dma_b_row_enc = 0;
        dma_a_checksum = 0; dma_b_checksum = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        // ── tile1: fully clean ───────────────────────────────────────────────
        t_start1 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;   // settle cycle, same as the other integration tbs

        for (k = 0; k < K; k = k+1) begin
            build_row(k);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done1 = cyc;
        ma1 = a_bad_mask; mb1 = b_bad_mask; ca1 = a_corrected_mask; cb1 = b_corrected_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL tile1 C[%0d][%0d]=%g expected=%g (clean)",
                             i, j, fp32_to_real(get_c(i,j)), C_ref[i][j]);
                    errors = errors + 1;
                end
        if (ma1 !== 0 || mb1 !== 0 || ca1 !== 0 || cb1 !== 0) begin
            $display("FAIL tile1 masks a_bad=%b b_bad=%b a_corr=%b b_corr=%b expected all 0",
                      ma1, mb1, ca1, cb1);
            errors = errors + 1;
        end
        @(posedge clk); #1;   // step past the 1-cycle done pulse

        // ── tile2: single-bit flip, one A element (idx=4) at k=6 ─────────────
        t_start2 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            build_row(k);
            if (k == 6) dma_a_row_enc[4*CODE_W + 3] = ~dma_a_row_enc[4*CODE_W + 3];
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done2 = cyc;
        ma2 = a_bad_mask; mb2 = b_bad_mask; ca2 = a_corrected_mask; cb2 = b_corrected_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL tile2 C[%0d][%0d]=%g expected=%g (A 1-bit flip, corrected)",
                             i, j, fp32_to_real(get_c(i,j)), C_ref[i][j]);
                    errors = errors + 1;
                end
        if (ma2 !== 0) begin $display("FAIL tile2 a_bad_mask=%b expected=0 (corrected, not dropped)", ma2); errors=errors+1; end
        if (mb2 !== 0) begin $display("FAIL tile2 b_bad_mask=%b expected=0", mb2); errors=errors+1; end
        if (ca2 !== (16'h1 << 6)) begin $display("FAIL tile2 a_corrected_mask=%b expected=%b", ca2, 16'h1<<6); errors=errors+1; end
        if (cb2 !== 0) begin $display("FAIL tile2 b_corrected_mask=%b expected=0", cb2); errors=errors+1; end
        @(posedge clk); #1;

        // ── tile3: single-bit flip, one B element (idx=9) at k=11 ────────────
        t_start3 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            build_row(k);
            if (k == 11) dma_b_row_enc[9*CODE_W + 3] = ~dma_b_row_enc[9*CODE_W + 3];
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done3 = cyc;
        ma3 = a_bad_mask; mb3 = b_bad_mask; ca3 = a_corrected_mask; cb3 = b_corrected_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL tile3 C[%0d][%0d]=%g expected=%g (B 1-bit flip, corrected)",
                             i, j, fp32_to_real(get_c(i,j)), C_ref[i][j]);
                    errors = errors + 1;
                end
        if (ma3 !== 0) begin $display("FAIL tile3 a_bad_mask=%b expected=0", ma3); errors=errors+1; end
        if (mb3 !== 0) begin $display("FAIL tile3 b_bad_mask=%b expected=0 (corrected, not dropped)", mb3); errors=errors+1; end
        if (ca3 !== 0) begin $display("FAIL tile3 a_corrected_mask=%b expected=0", ca3); errors=errors+1; end
        if (cb3 !== (16'h1 << 11)) begin $display("FAIL tile3 b_corrected_mask=%b expected=%b", cb3, 16'h1<<11); errors=errors+1; end
        @(posedge clk); #1;

        // ── tile4: two-bit flip within the SAME A element (idx=2) at k=7 ─────
        t_start4 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            build_row(k);
            if (k == 7) begin
                dma_a_row_enc[2*CODE_W + 3] = ~dma_a_row_enc[2*CODE_W + 3];
                dma_a_row_enc[2*CODE_W + 5] = ~dma_a_row_enc[2*CODE_W + 5];
            end
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done4 = cyc;
        ma4 = a_bad_mask; mb4 = b_bad_mask; ca4 = a_corrected_mask; cb4 = b_corrected_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_drop7[i][j])) begin
                    $display("FAIL tile4 C[%0d][%0d]=%g expected=%g (A 2-bit flip, uncorrectable, dropped)",
                             i, j, fp32_to_real(get_c(i,j)), C_drop7[i][j]);
                    errors = errors + 1;
                end
        if (ma4 !== (16'h1 << 7)) begin $display("FAIL tile4 a_bad_mask=%b expected=%b", ma4, 16'h1<<7); errors=errors+1; end
        if (mb4 !== 0) begin $display("FAIL tile4 b_bad_mask=%b expected=0", mb4); errors=errors+1; end
        if (ca4 !== 0) begin $display("FAIL tile4 a_corrected_mask=%b expected=0 (uncorrectable, not corrected)", ca4); errors=errors+1; end
        if (cb4 !== 0) begin $display("FAIL tile4 b_corrected_mask=%b expected=0", cb4); errors=errors+1; end
        @(posedge clk); #1;

        // ── tile5: two SEPARATE single-bit flips in two DIFFERENT A elements
        //    (idx=2, idx=9), same k=13, same transfer — the exact case
        //    whole-row ECC coding would have failed ─────────────────────────
        t_start5 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            build_row(k);
            if (k == 13) begin
                dma_a_row_enc[2*CODE_W + 3] = ~dma_a_row_enc[2*CODE_W + 3];
                dma_a_row_enc[9*CODE_W + 3] = ~dma_a_row_enc[9*CODE_W + 3];
            end
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done5 = cyc;
        ma5 = a_bad_mask; mb5 = b_bad_mask; ca5 = a_corrected_mask; cb5 = b_corrected_mask;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL tile5 C[%0d][%0d]=%g expected=%g (2 separate 1-bit flips, both corrected)",
                             i, j, fp32_to_real(get_c(i,j)), C_ref[i][j]);
                    errors = errors + 1;
                end
        if (ma5 !== 0) begin
            $display("FAIL tile5 a_bad_mask=%b expected=0 (per-element ECC should fix both independently)", ma5);
            errors = errors + 1;
        end
        if (mb5 !== 0) begin $display("FAIL tile5 b_bad_mask=%b expected=0", mb5); errors=errors+1; end
        if (ca5 !== (16'h1 << 13)) begin $display("FAIL tile5 a_corrected_mask=%b expected=%b", ca5, 16'h1<<13); errors=errors+1; end
        if (cb5 !== 0) begin $display("FAIL tile5 b_corrected_mask=%b expected=0", cb5); errors=errors+1; end

        $display("────────────────────────────────────────");
        $display("tile1 (clean)              latency=%0d  a_bad=%b b_bad=%b a_corr=%b b_corr=%b", t_done1-t_start1, ma1, mb1, ca1, cb1);
        $display("tile2 (A 1-bit @k=6)       latency=%0d  a_bad=%b b_bad=%b a_corr=%b b_corr=%b", t_done2-t_start2, ma2, mb2, ca2, cb2);
        $display("tile3 (B 1-bit @k=11)      latency=%0d  a_bad=%b b_bad=%b a_corr=%b b_corr=%b", t_done3-t_start3, ma3, mb3, ca3, cb3);
        $display("tile4 (A 2-bit @k=7)       latency=%0d  a_bad=%b b_bad=%b a_corr=%b b_corr=%b", t_done4-t_start4, ma4, mb4, ca4, cb4);
        $display("tile5 (A 2x1-bit @k=13)    latency=%0d  a_bad=%b b_bad=%b a_corr=%b b_corr=%b", t_done5-t_start5, ma5, mb5, ca5, cb5);
        if ((t_done2-t_start2) !== (t_done1-t_start1) ||
            (t_done3-t_start3) !== (t_done1-t_start1) ||
            (t_done4-t_start4) !== (t_done1-t_start1) ||
            (t_done5-t_start5) !== (t_done1-t_start1)) begin
            $display("FAIL: a corrected/dropped tile took a different number of cycles — stall/retry detected");
            errors = errors + 1;
        end else
            $display("no stall on any ECC pattern CONFIRMED: all five tiles took identical latency");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
