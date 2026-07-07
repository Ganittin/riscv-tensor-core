`timescale 1ns/1ps
module scratchpad_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16;
    reg clk, we_a, we_b;
    reg [3:0] dma_k, k_step;
    reg  [ROWS*DATA_W-1:0] dma_a_row;
    reg  [COLS*DATA_W-1:0] dma_b_row;
    wire [ROWS*DATA_W-1:0] a_flat;
    wire [COLS*DATA_W-1:0] b_flat;
    wire valid_flat_a, valid_flat_b;

    // single-buffer regression: pin both halves to bank 0, checksums always ok
    reg wr_buf = 0, rd_buf = 0, a_strip_ok = 1, b_strip_ok = 1;

    scratchpad #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W)) dut (
        .clk(clk),.we_a(we_a),.we_b(we_b),.wr_buf(wr_buf),.rd_buf(rd_buf),
        .a_strip_ok(a_strip_ok),.b_strip_ok(b_strip_ok),
        .dma_k(dma_k),.dma_a_row(dma_a_row),.dma_b_row(dma_b_row),
        .k_step(k_step),.a_flat(a_flat),.b_flat(b_flat),
        .valid_flat_a(valid_flat_a),.valid_flat_b(valid_flat_b)
    );

    initial clk=0;
    always #5 clk=~clk;

    function [DATA_W-1:0] get_a; input integer ii;
        get_a = a_flat[ii*DATA_W +: DATA_W]; endfunction
    function [DATA_W-1:0] get_b; input integer jj;
        get_b = b_flat[jj*DATA_W +: DATA_W]; endfunction

    integer k, i, errors;
    initial begin
        errors=0; we_a=0; we_b=0; dma_k=0; k_step=0;
        dma_a_row=0; dma_b_row=0;
        repeat(2) @(posedge clk); #1;

        $display("── DMA loading %0d k-slices ──", K);
        for (k=0; k<K; k=k+1) begin
            dma_k = k;
            for (i=0; i<ROWS; i=i+1) dma_a_row[i*DATA_W +: DATA_W] = k+1;
            for (i=0; i<COLS; i=i+1) dma_b_row[i*DATA_W +: DATA_W] = k+10;
            we_a=1; we_b=1; @(posedge clk); #1;
        end
        we_a=0; we_b=0;
        $display("  done — %0d bytes written", K*(ROWS+COLS)*DATA_W/8);

        $display("── MAC reads ──");
        for (k=0; k<K; k=k+1) begin
            k_step=k; @(posedge clk); #1; @(posedge clk); #1;
            for (i=0; i<ROWS; i=i+1)
                if (get_a(i) !== k+1) begin
                    $display("FAIL a[k=%0d][%0d]=%0d exp=%0d",k,i,get_a(i),k+1);
                    errors=errors+1; end
            for (i=0; i<COLS; i=i+1)
                if (get_b(i) !== k+10) begin
                    $display("FAIL b[k=%0d][%0d]=%0d exp=%0d",k,i,get_b(i),k+10);
                    errors=errors+1; end
            if (valid_flat_a !== 1'b1) begin
                $display("FAIL valid_flat_a[k=%0d]=%b exp=1", k, valid_flat_a);
                errors=errors+1; end
            if (valid_flat_b !== 1'b1) begin
                $display("FAIL valid_flat_b[k=%0d]=%b exp=1", k, valid_flat_b);
                errors=errors+1; end
            $display("  k=%0d  a[0]=%0d b[0]=%0d valid_a=%b valid_b=%b  OK",
                      k, get_a(0), get_b(0), valid_flat_a, valid_flat_b);
        end

        $display("\n────────────────────────────────────────");
        $display("banks:    A[%0d][%0d]  B[%0d][%0d]", K,ROWS,K,COLS);
        $display("capacity: %0d bytes", K*(ROWS+COLS)*DATA_W/8);
        $display("read bw:  %0d bits/cycle", (ROWS+COLS)*DATA_W);
        $display("errors:   %0d", errors);
        $display("%s", errors==0 ? "ALL PASSED" : "FAILURES");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
