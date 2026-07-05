// 16x16 MAC array — 256 cells, one clock, 512 FLOPs per cycle
// Same pattern as 4x4, parameters do the work

module mac_array16 #(
    parameter ROWS   = 16,
    parameter COLS   = 16,
    parameter DATA_W = 16,
    parameter ACC_W  = 32
)(
    input  wire                           clk, rst_n, clear, en,
    input  wire [ROWS*DATA_W-1:0]         a_flat,   // 16 scalars, one per row
    input  wire [COLS*DATA_W-1:0]         b_flat,   // 16 scalars, one per col
    output wire [ROWS*COLS*ACC_W-1:0]     acc_flat  // 256 accumulators
);
    genvar gi, gj;
    generate
        for (gi = 0; gi < ROWS; gi = gi+1) begin : GI
            for (gj = 0; gj < COLS; gj = gj+1) begin : GJ
                mac_cell #(.DATA_W(DATA_W),.ACC_W(ACC_W)) u (
                    .clk  (clk), .rst_n(rst_n), .clear(clear), .en(en),
                    .a    (a_flat   [gi*DATA_W          +: DATA_W]),
                    .b    (b_flat   [gj*DATA_W          +: DATA_W]),
                    .acc  (acc_flat [(gi*COLS+gj)*ACC_W +: ACC_W ])
                );
            end
        end
    endgenerate
endmodule
