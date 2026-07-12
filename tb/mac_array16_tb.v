`timescale 1ns/1ps
`include "fp_test_utils.vh"

module mac_array16_tb;
    parameter ROWS   = 16;
    parameter COLS   = 16;
    parameter DATA_W = 16;
    parameter ACC_W  = 32;
    parameter K      = 16;

    reg                          clk, rst_n, clear, en;
    reg  [ROWS*DATA_W-1:0]       a_flat;
    reg  [COLS*DATA_W-1:0]       b_flat;
    wire [ROWS*COLS*ACC_W-1:0]   acc_flat;

    mac_array16 #(.ROWS(ROWS),.COLS(COLS),.DATA_W(DATA_W),.ACC_W(ACC_W)) dut (
        .clk(clk),.rst_n(rst_n),.clear(clear),.en(en),
        .a_flat(a_flat),.b_flat(b_flat),.acc_flat(acc_flat)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer A [0:15][0:15];
    integer B [0:15][0:15];
    real    C_ref [0:15][0:15];
    integer i, j, k, errors, total_macs;

    function [ACC_W-1:0] get_acc;
        input integer ii, jj;
        get_acc = acc_flat[(ii*COLS+jj)*ACC_W +: ACC_W];
    endfunction

    initial begin
        errors = 0; total_macs = 0;

        // A[i][j] = i+1, B = identity → C = A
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
            end

        rst_n = 0; clear = 0; en = 0; a_flat = 0; b_flat = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1;
        clear = 1; @(posedge clk); #1; clear = 0;

        // drive K steps — 256 MACs fire every cycle
        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < 16; i = i+1)
                a_flat[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
            for (j = 0; j < 16; j = j+1)
                b_flat[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
            en = 1; @(posedge clk); #1;
            total_macs = total_macs + 256;
        end
        en = 0;

        // verify all 256
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_acc(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL C[%0d][%0d]=%g expected=%g",
                             i,j,fp32_to_real(get_acc(i,j)),C_ref[i][j]);
                    errors = errors + 1;
                end

        $display("────────────────────────────────────────");
        $display("array:     16x16 = 256 MAC cells");
        $display("k-steps:   %0d cycles", K);
        $display("MACs fired: %0d", total_macs);
        $display("FLOPs:      %0d  (×2 for mul+add)", total_macs*2);
        $display("errors:     %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
