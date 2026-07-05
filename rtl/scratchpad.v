// double-buffered: bank depth is 2*K, split into a write half (wr_buf) and
// a read half (rd_buf) so the loader can fill the "shadow" half while the
// MAC array is still reading the "active" half from the other one.
module scratchpad #(
    parameter ROWS   = 16,
    parameter COLS   = 16,
    parameter K      = 16,
    parameter DATA_W = 16
)(
    input  wire                     clk,
    input  wire                     we_a, we_b,
    input  wire                     wr_buf, rd_buf,
    input  wire [$clog2(K)-1:0]     dma_k,
    input  wire [ROWS*DATA_W-1:0]   dma_a_row,
    input  wire [COLS*DATA_W-1:0]   dma_b_row,
    input  wire [$clog2(K)-1:0]     k_step,
    output reg  [ROWS*DATA_W-1:0]   a_flat,
    output reg  [COLS*DATA_W-1:0]   b_flat
);
    reg [ROWS*DATA_W-1:0] bank_a [0:2*K-1];
    reg [COLS*DATA_W-1:0] bank_b [0:2*K-1];

    integer _si;
    initial begin
        for (_si=0; _si<2*K; _si=_si+1) begin
            bank_a[_si] = 0;
            bank_b[_si] = 0;
        end
    end

    always @(posedge clk) begin
        if (we_a) bank_a[{wr_buf, dma_k}] <= dma_a_row;
        if (we_b) bank_b[{wr_buf, dma_k}] <= dma_b_row;
    end

    always @(posedge clk) begin
        a_flat <= bank_a[{rd_buf, k_step}];
        b_flat <= bank_b[{rd_buf, k_step}];
    end
endmodule
