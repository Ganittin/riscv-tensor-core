// 4x4 MAC array — 16 cells, A rows broadcast, B cols broadcast
// acc[i][j] += A[i][k] * B[k][j]  each clock when en=1

module mac_array #(
    parameter ROWS   = 4,
    parameter COLS   = 4,
    parameter DATA_W = 16,
    parameter ACC_W  = 32
)(
    input  wire                           clk, rst_n, clear, en,
    input  wire [ROWS*DATA_W-1:0]         a_flat,
    input  wire [COLS*DATA_W-1:0]         b_flat,
    output wire [ROWS*COLS*ACC_W-1:0]     acc_flat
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
