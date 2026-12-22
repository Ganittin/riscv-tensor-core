// Reference for the mac_cell proof (formal/mac_cell.sby). NOT part of the design.
// This is rtl/mac_cell.v as it was before the carry-save rewrite, unchanged
// except for its name and the st_* outputs: one register, one plain
// acc_w <= acc_w + addend. Leave it alone when mac_cell.v changes; it's the
// simple version the fast one has to agree with.

module mac_cell_ref #(
    parameter DATA_W = 16,
    parameter ACC_W  = 32,
    parameter GUARD  = 12
)(
    input  wire                clk,
    input  wire                rst_n,   // active-low async reset
    input  wire                clear,   // sync: zero the accumulator (tile boundary)
    input  wire                en,      // enable: accumulate this cycle
    input  wire [DATA_W-1:0]   a,       // operand A (scalar broadcast row), fp16
    input  wire [DATA_W-1:0]   b,       // operand B (from scratchpad col), fp16
    output wire [ACC_W-1:0]    acc,     // exact running sum, rounded to fp32
    // internal state, brought out for the proof
    output wire signed [80+GUARD:0] st_acc_w,
    output wire signed [80+GUARD:0] st_addend,
    output wire                st_spec,
    output wire [31:0]         st_spec_val
);
    localparam FRAC  = 48;                 // LSB = 2^-48
    localparam FRAME = 80;                 // every finite product fits here
    localparam WIDE  = FRAME + GUARD + 1;  // + headroom + sign
    localparam [31:0] DEFAULT_QNAN = 32'h7FC0_0000;

    // ── exact product, as fp32 ────────────────────────────────────────────────
    wire [31:0] product;
    fp16_mul u_mul (.a(a), .b(b), .result(product));

    wire        p_sign = product[31];
    wire [7:0]  p_exp  = product[30:23];
    wire [22:0] p_frac = product[22:0];
    wire        p_spec = (p_exp == 8'hFF);
    wire        p_nan  = p_spec && (p_frac != 0);
    wire        p_inf  = p_spec && (p_frac == 0);
    wire        p_zero = (p_exp == 8'd0);   // products are never fp32-subnormal

    // ── align into the fixed-point frame ──────────────────────────────────────
    // value = {1,frac} × 2^(exp-150) = {1,frac} × 2^(exp-102) LSBs, and a
    // finite nonzero product has exp in [79,158] (2^-48 .. <2^32), so shift
    // left by exp-79 then drop 23 bits. Those dropped bits are always zero:
    // the product only has 22 significant bits and is a multiple of 2^-48.
    wire [7:0]          t       = p_exp - 8'd79;
    wire [FRAME+23:0]   shifted = {{FRAME{1'b0}}, 1'b1, p_frac} << t;
    wire [FRAME-1:0]    p_mag   = (p_spec || p_zero) ? {FRAME{1'b0}} : shifted[FRAME+22:23];
    wire signed [WIDE-1:0] addend = p_sign ? -$signed({{(WIDE-FRAME){1'b0}}, p_mag})
                                           :  $signed({{(WIDE-FRAME){1'b0}}, p_mag});

    // ── accumulator + inf/NaN side state ──────────────────────────────────────
    reg signed [WIDE-1:0] acc_w;
    reg                   spec;       // acc is inf or NaN; value in spec_val
    reg        [31:0]     spec_val;
    wire acc_nan = spec && (spec_val[22:0] != 0);
    wire acc_inf = spec && (spec_val[22:0] == 0);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_w <= 0; spec <= 1'b0; spec_val <= 32'd0;
        end else if (clear) begin
            acc_w <= 0; spec <= 1'b0; spec_val <= 32'd0;   // +0.0
        end else if (en) begin
            acc_w <= acc_w + addend;
            // same priority fp32_add.v applied to (acc, product) every step
            if (acc_nan)
                ;                                            // NaN sticks
            else if (p_nan) begin
                spec <= 1'b1; spec_val <= product | 32'h0040_0000;   // quiet
            end else if (acc_inf && p_inf) begin
                if (spec_val[31] != p_sign) spec_val <= DEFAULT_QNAN; // inf + -inf
            end else if (p_inf) begin
                spec <= 1'b1; spec_val <= product;
            end
        end
    end

    // ── single rounding step ──────────────────────────────────────────────────
    wire [31:0] rounded;
    acc_round #(.W(WIDE), .FRAC(FRAC)) u_round (.acc(acc_w), .result(rounded));

    assign acc = spec ? spec_val : rounded;

    assign st_acc_w    = acc_w;
    assign st_addend   = addend;
    assign st_spec     = spec;
    assign st_spec_val = spec_val;

endmodule
