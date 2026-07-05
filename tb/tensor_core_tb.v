`timescale 1ns/1ps
// integration test: drives tensor_core.v end-to-end through the real DMA
// interface (FSM -> scratchpad -> mac_array16 -> output register), unlike
// mac_array16_tb.v which drives a_flat/b_flat directly and never exercises
// the scratchpad's registered-read latency the PRIME state was built to fix.

module tensor_core_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16, ACC_W=32;

    reg clk, rst_n, start;
    reg [ROWS*DATA_W-1:0] dma_a_row;
    reg [COLS*DATA_W-1:0] dma_b_row;
    wire done;
    wire [ROWS*COLS*ACC_W-1:0] result;

    tensor_core #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W),.ACC_W(ACC_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .dma_a_row(dma_a_row), .dma_b_row(dma_b_row),
        .done(done), .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer A [0:15][0:15];
    integer B [0:15][0:15];
    integer C_ref [0:15][0:15];
    integer i, j, k, errors;

    function [ACC_W-1:0] get_c;
        input integer ii, jj;
        get_c = result[(ii*COLS+jj)*ACC_W +: ACC_W];
    endfunction

    initial begin
        $dumpfile("tensor_core.vcd");
        $dumpvars(0, tensor_core_tb);

        errors = 0;

        // A[i][j] = i+1, B = identity -> C = A  (same vectors as mac_array16_tb.v)
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                A[i][j] = i + 1;
                B[i][j] = (i == j) ? 1 : 0;
            end

        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                C_ref[i][j] = 0;
                for (k = 0; k < K; k = k+1)
                    C_ref[i][j] = C_ref[i][j] + A[i][k] * B[k][j];
            end

        rst_n = 0; start = 0; dma_a_row = 0; dma_b_row = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        start = 1; @(posedge clk); #1; start = 0;

        // LOAD's first window (dma_cnt=0, we_a still 0) is a settle cycle —
        // burn it before the row loop so row k lands in the window the
        // scratchpad actually samples for bank[k].
        @(posedge clk); #1;

        // one K-column of A (all ROWS values) + one K-row of B (all COLS
        // values) presented per cycle, K cycles total
        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1)
                dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1)
                dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            @(posedge clk); #1;
        end

        wait (done); #1;

        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== C_ref[i][j]) begin
                    $display("FAIL C[%0d][%0d]=%0d expected=%0d",
                             i, j, get_c(i,j), C_ref[i][j]);
                    errors = errors + 1;
                end

        $display("────────────────────────────────────────");
        $display("tensor_core integration: FSM + scratchpad + mac_array16 + drain");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
