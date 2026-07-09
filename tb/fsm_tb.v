`timescale 1ns/1ps
module fsm_tb;
    parameter K=16, DMA_LAT=8;

    reg  clk, rst_n, start, a_strip_ok = 1, b_strip_ok = 1;
    reg  a_ecc_corrected = 0, b_ecc_corrected = 0;
    wire clear, en, drain, done, we_a, we_b;
    wire [$clog2(K)-1:0]      k_step, dma_k;
    wire wr_buf, rd_buf, load_ready;
    wire [K-1:0]              a_bad_mask, b_bad_mask;
    wire [K-1:0]              a_corrected_mask, b_corrected_mask;

    tensor_fsm #(.K(K)) dut (
        .clk(clk),.rst_n(rst_n),.start(start),
        .a_strip_ok(a_strip_ok),.b_strip_ok(b_strip_ok),
        .a_ecc_corrected(a_ecc_corrected),.b_ecc_corrected(b_ecc_corrected),
        .clear(clear),.en(en),.k_step(k_step),
        .we_a(we_a),.we_b(we_b),.dma_k(dma_k),
        .drain(drain),.done(done),
        .wr_buf(wr_buf),.rd_buf(rd_buf),.load_ready(load_ready),
        .a_bad_mask(a_bad_mask),.b_bad_mask(b_bad_mask),
        .a_corrected_mask(a_corrected_mask),.b_corrected_mask(b_corrected_mask)
    );

    initial clk=0;
    always #5 clk=~clk;

    integer cycle;
    initial begin
        $dumpfile("fsm.vcd");
        $dumpvars(0, fsm_tb);
        rst_n=0; start=0; cycle=0;
        repeat(2) @(posedge clk); #1;
        rst_n=1; @(posedge clk); #1;

        $display("cycle | state signals");
        $display("------+-------------------------------------------");

        start=1; @(posedge clk); #1; start=0;

        repeat(DMA_LAT + K + 6) begin
            $display(" %4d | clear=%b en=%b k=%2d we_a=%b drain=%b done=%b load_ready=%b",
                     cycle, clear, en, k_step, we_a, drain, done, load_ready);
            cycle=cycle+1;
            @(posedge clk); #1;
        end

        $display("\n────────────────────────────────────────────────");
        $display("FSM sequenced: %0d DMA cycles + 1 clear + %0d compute + 1 drain",
                 DMA_LAT, K);
        $display("total tile latency: %0d cycles", DMA_LAT+1+K+1+1);
        $display("────────────────────────────────────────────────");
        $finish;
    end
endmodule
