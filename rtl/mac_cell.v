// ── MAC cell ─────────────────────────────────────────────────────────────────
// Single-cycle multiply, registered accumulate.
// One clock: acc <= acc + (a * b)
// clear resets acc to zero (use at tile boundary)
//
// widths:
//   DATA_W  — input operand width (e.g. 16 for fp16, 8 for int8)
//   ACC_W   — accumulator width  (must be >= 2*DATA_W to hold full product)
//
// In a real tensor core:
//   DATA_W=16  ACC_W=32  (fp16 inputs, fp32 accumulator)
//   DATA_W=8   ACC_W=32  (int8 inputs, int32 accumulator)
// We use integer arithmetic here so iverilog can simulate without FPU model.

module mac_cell #(
    parameter DATA_W = 16,
    parameter ACC_W  = 32
)(
    input  wire                clk,
    input  wire                rst_n,   // active-low async reset
    input  wire                clear,   // sync: zero the accumulator (tile boundary)
    input  wire                en,      // enable: accumulate this cycle
    input  wire [DATA_W-1:0]   a,       // operand A (scalar broadcast row)
    input  wire [DATA_W-1:0]   b,       // operand B (from scratchpad col)
    output reg  [ACC_W-1:0]    acc      // running partial sum
);

    // ── combinational multiply ────────────────────────────────────────────────
    // Product is 2*DATA_W bits wide, zero-extended to ACC_W
    wire [2*DATA_W-1:0] product;
    assign product = a * b;   // synthesizes to a multiplier tree in ASIC/FPGA

    // ── registered accumulate ─────────────────────────────────────────────────
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            acc <= {ACC_W{1'b0}};
        else if (clear)
            acc <= {ACC_W{1'b0}};        // tile boundary: reset before new tile
        else if (en)
            acc <= acc + {{(ACC_W-2*DATA_W){1'b0}}, product};
    end

endmodule
