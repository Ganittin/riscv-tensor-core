// ── wide fixed-point accumulator → FP32, round-to-nearest-even ──────────────
// Converts a signed two's-complement fixed-point value (W bits, LSB worth
// 2^-FRAC) to the nearest fp32, ties to even. Combinational.
//
// This is the only rounding step in the MAC datapath (see mac_cell.v): the
// accumulator sums fp16 products exactly, and the value is rounded once, here,
// on its way out. It's the same normalize/round work fp32_add.v does at the
// tail of every add — find the leading one, shift it to the top, round on
// guard/sticky — done once per tile instead of once per k-step.
//
// For mac_cell's format (FRAC=48, W=93) two branches fp32_add needs simply
// can't happen, so they're not here:
//   overflow  — the largest possible |sum| is under 2^44; fp32 tops out ~2^128
//   subnormal — the smallest nonzero |sum| is 2^-48; fp32 normals reach 2^-126
// so every nonzero result is a normal fp32 with biased exponent p - FRAC + 127,
// where p is the leading one's bit position. Zero is always +0.

module acc_round #(
    parameter W    = 93,   // accumulator width, including sign
    parameter FRAC = 48    // fractional bits (LSB = 2^-FRAC)
)(
    input  wire signed [W-1:0] acc,
    output reg         [31:0]  result
);
    wire         sign = acc[W-1];
    wire [W-1:0] mag  = sign ? -acc : acc;

    // leading one (explicit found flag, same pattern as fp32_add.v)
    integer   j;
    reg [7:0] p;
    reg       found;
    always @* begin
        p     = 0;
        found = 1'b0;
        for (j = W-1; j >= 0; j = j - 1)
            if (mag[j] && !found) begin
                p     = j;
                found = 1'b1;
            end
    end

    // shift the leading one to bit W-1; the 23 bits under it are the
    // mantissa, the next is guard, everything below that is sticky
    wire [W-1:0] norm   = mag << (W-1 - p);
    wire [22:0]  mant   = norm[W-2 -: 23];
    wire         guard  = norm[W-25];
    wire         sticky = |norm[W-26:0];
    wire         rnd_up = guard & (sticky | mant[0]);
    wire [23:0]  mant_r = mant + rnd_up;        // [23] = carried into the exponent
    wire [7:0]   exp_b  = p - FRAC + 127;

    always @* begin
        if (!found)
            result = 32'd0;
        else if (mant_r[23])
            result = {sign, exp_b + 8'd1, 23'd0};
        else
            result = {sign, exp_b, mant_r[22:0]};
    end
endmodule
