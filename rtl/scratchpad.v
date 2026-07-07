// double-buffered: bank depth is 2*K, split into a write half (wr_buf) and
// a read half (rd_buf) so the loader can fill the "shadow" half while the
// MAC array is still reading the "active" half from the other one.
//
// valid_a_mem/valid_b_mem track, per strip slot, whether that strip's
// Fletcher-32 checksum matched when it was written (a_strip_ok/b_strip_ok).
// They're read out through the same registered pipeline as a_flat/b_flat
// (one cycle of latency), so valid_flat_a/valid_flat_b line up with
// a_flat/b_flat/en at the MAC array for free — no changes needed to the
// FSM's k_step/en timing.
module scratchpad #(
    parameter ROWS   = 16,
    parameter COLS   = 16,
    parameter K      = 16,
    parameter DATA_W = 16
)(
    input  wire                     clk,
    input  wire                     we_a, we_b,
    input  wire                     wr_buf, rd_buf,
    input  wire                     a_strip_ok, b_strip_ok,
    input  wire [$clog2(K)-1:0]     dma_k,
    input  wire [ROWS*DATA_W-1:0]   dma_a_row,
    input  wire [COLS*DATA_W-1:0]   dma_b_row,
    input  wire [$clog2(K)-1:0]     k_step,
    output reg  [ROWS*DATA_W-1:0]   a_flat,
    output reg  [COLS*DATA_W-1:0]   b_flat,
    output reg                      valid_flat_a,
    output reg                      valid_flat_b
);
    reg [ROWS*DATA_W-1:0] bank_a [0:2*K-1];
    reg [COLS*DATA_W-1:0] bank_b [0:2*K-1];
    reg                   valid_a_mem [0:2*K-1];
    reg                   valid_b_mem [0:2*K-1];

    integer _si;
    initial begin
        for (_si=0; _si<2*K; _si=_si+1) begin
            bank_a[_si] = 0;
            bank_b[_si] = 0;
            valid_a_mem[_si] = 1'b0;
            valid_b_mem[_si] = 1'b0;
        end
    end

    always @(posedge clk) begin
        if (we_a) begin
            bank_a[{wr_buf, dma_k}]      <= dma_a_row;
            valid_a_mem[{wr_buf, dma_k}] <= a_strip_ok;
        end
        if (we_b) begin
            bank_b[{wr_buf, dma_k}]      <= dma_b_row;
            valid_b_mem[{wr_buf, dma_k}] <= b_strip_ok;
        end
    end

    always @(posedge clk) begin
        a_flat       <= bank_a[{rd_buf, k_step}];
        b_flat       <= bank_b[{rd_buf, k_step}];
        valid_flat_a <= valid_a_mem[{rd_buf, k_step}];
        valid_flat_b <= valid_b_mem[{rd_buf, k_step}];
    end
endmodule
