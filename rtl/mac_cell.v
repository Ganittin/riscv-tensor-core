// ── MAC cell ─────────────────────────────────────────────────────────────────
// Single-cycle fp16 multiply, registered fp32 accumulate.
// One clock: acc <= acc + fp32(a * b), both a and b IEEE 754 half-precision.
// clear resets acc to +0.0 (use at tile boundary).
//
// DATA_W=16 (fp16 operands), ACC_W=32 (fp32 accumulator) are the only
// meaningful widths now — fp16_mul/fp32_add are fixed-format, not
// parameterized over width, so this module is no longer generic over
// int8/other data types the way the old integer version was.
//
// fp16_mul is exact (see fp16_mul.v), so all rounding error in this cell
// comes from the fp32 accumulate, same as real tensor-core hardware.

module mac_cell #(
    parameter DATA_W = 16,
    parameter ACC_W  = 32
)(
    input  wire                clk,
    input  wire                rst_n,   // active-low async reset
    input  wire                clear,   // sync: zero the accumulator (tile boundary)
    input  wire                en,      // enable: accumulate this cycle
    input  wire [DATA_W-1:0]   a,       // operand A (scalar broadcast row), fp16
    input  wire [DATA_W-1:0]   b,       // operand B (from scratchpad col), fp16
    output reg  [ACC_W-1:0]    acc      // running partial sum, fp32
);

    // ── combinational fp16 multiply, fp32 accumulate ──────────────────────────
    wire [ACC_W-1:0] product;
    wire [ACC_W-1:0] acc_next;

    fp16_mul u_mul (.a(a), .b(b), .result(product));
    fp32_add u_add (.a(acc), .b(product), .result(acc_next));

    // ── registered accumulate ─────────────────────────────────────────────────
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            acc <= {ACC_W{1'b0}};
        else if (clear)
            acc <= {ACC_W{1'b0}};        // tile boundary: reset before new tile (+0.0)
        else if (en)
            acc <= acc_next;
    end

endmodule
