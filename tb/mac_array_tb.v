// ── 4×4 MAC array testbench ──────────────────────────────────────────────────
// Computes C = A * B where A,B are 4×4 fp16 matrices, C accumulates in fp32.
// Drives the array one k-column at a time, verifies all 16 outputs.
// All values are small integers -- exact in fp16, and fp32 accumulation of
// them is exact too -- so bit-exact comparison against real_to_fp32(int) is
// safe without worrying about rounding.

`timescale 1ns/1ps
`include "fp_test_utils.vh"

module mac_array_tb;

    parameter ROWS   = 4;
    parameter COLS   = 4;
    parameter DATA_W = 16;
    parameter ACC_W  = 32;
    parameter CLK_PERIOD = 10;

    reg                          clk, rst_n, clear, en;
    reg  [ROWS*DATA_W-1:0]       a_flat;
    reg  [COLS*DATA_W-1:0]       b_flat;
    wire [ROWS*COLS*ACC_W-1:0]   acc_flat;

    mac_array #(.ROWS(ROWS),.COLS(COLS),.DATA_W(DATA_W),.ACC_W(ACC_W)) dut (
        .clk(clk),.rst_n(rst_n),.clear(clear),.en(en),
        .a_flat(a_flat),.b_flat(b_flat),.acc_flat(acc_flat)
    );

    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // helper: extract acc[i][j]
    function [ACC_W-1:0] get_acc;
        input integer ii, jj;
        get_acc = acc_flat[(ii*COLS+jj+1)*ACC_W-1 -: ACC_W];
    endfunction

    // test matrices (small integers, easy to verify by hand)
    // A = [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]]
    // B = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]  (identity → C = A)
    integer A [0:3][0:3];
    integer B [0:3][0:3];
    real    C_ref [0:3][0:3];
    integer errors, i, j, k;

    initial begin
        $dumpfile("mac_array.vcd");
        $dumpvars(0, mac_array_tb);
        errors = 0;

        // fill A
        for (i = 0; i < 4; i = i+1)
            for (j = 0; j < 4; j = j+1)
                A[i][j] = i*4 + j + 1;

        // B = identity
        for (i = 0; i < 4; i = i+1)
            for (j = 0; j < 4; j = j+1)
                B[i][j] = (i == j) ? 1 : 0;

        // reference: C = A * B = A
        for (i = 0; i < 4; i = i+1)
            for (j = 0; j < 4; j = j+1) begin
                C_ref[i][j] = 0.0;
                for (k = 0; k < 4; k = k+1)
                    C_ref[i][j] = C_ref[i][j] + A[i][k] * B[k][j];
            end

        // reset
        rst_n = 0; clear = 0; en = 0; a_flat = 0; b_flat = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1;

        // clear accumulators
        clear = 1; @(posedge clk); #1; clear = 0;

        $display("\n── driving 4 k-steps ──");
        for (k = 0; k < 4; k = k+1) begin
            // pack A column k: a_flat[i] = A[i][k]  (fp16-encoded)
            for (i = 0; i < 4; i = i+1)
                a_flat[(i+1)*DATA_W-1 -: DATA_W] = real_to_fp16(A[i][k]);
            // pack B row k: b_flat[j] = B[k][j]  (fp16-encoded)
            for (j = 0; j < 4; j = j+1)
                b_flat[(j+1)*DATA_W-1 -: DATA_W] = real_to_fp16(B[k][j]);

            en = 1;
            @(posedge clk); #1;
            $display("  k=%0d: all 16 MACs fired", k);
        end
        en = 0;

        // verify all 16 outputs
        $display("\n── verifying C[i][j] ──");
        for (i = 0; i < 4; i = i+1)
            for (j = 0; j < 4; j = j+1) begin
                if (get_acc(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL C[%0d][%0d] = %g, expected %g",
                             i, j, fp32_to_real(get_acc(i,j)), C_ref[i][j]);
                    errors = errors + 1;
                end else
                    $display("  C[%0d][%0d] = %g  OK", i, j, fp32_to_real(get_acc(i,j)));
            end

        // test tile boundary: clear and run second tile (A*2I)
        $display("\n── tile 2: A * 2I ──");
        clear = 1; @(posedge clk); #1; clear = 0;
        for (i = 0; i < 4; i = i+1)
            for (j = 0; j < 4; j = j+1)
                B[i][j] = (i == j) ? 2 : 0;

        for (k = 0; k < 4; k = k+1) begin
            for (i = 0; i < 4; i = i+1)
                a_flat[(i+1)*DATA_W-1 -: DATA_W] = real_to_fp16(A[i][k]);
            for (j = 0; j < 4; j = j+1)
                b_flat[(j+1)*DATA_W-1 -: DATA_W] = real_to_fp16(B[k][j]);
            en = 1; @(posedge clk); #1;
        end
        en = 0;

        for (i = 0; i < 4; i = i+1)
            for (j = 0; j < 4; j = j+1) begin
                real rr;
                rr = 0.0;
                for (k = 0; k < 4; k = k+1)
                    rr = rr + A[i][k] * ((k==j)?2:0);
                if (get_acc(i,j) !== real_to_fp32(rr)) begin
                    $display("FAIL tile2 C[%0d][%0d]=%g expected=%g",
                             i,j,fp32_to_real(get_acc(i,j)),rr);
                    errors = errors + 1;
                end
            end
        $display("  tile 2 done");

        $display("\n────────────────────────────────");
        if (errors == 0)
            $display("ALL TESTS PASSED — 16 MACs, 2 tiles");
        else
            $display("%0d FAILURE(S)", errors);
        $display("────────────────────────────────\n");
        $finish;
    end

endmodule
