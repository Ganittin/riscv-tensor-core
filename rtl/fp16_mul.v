// ── FP16 × FP16 → FP32 multiplier ────────────────────────────────────────────
// IEEE 754 half-precision inputs, single-precision product. Combinational,
// single cycle (same timing contract as the integer mac_cell it replaces).
//
// This multiply is always exact: two fp16 significands (11 bits each, with
// the implicit leading 1) produce a 22-bit product, which always fits inside
// fp32's 23-bit mantissa field, and fp16's widest possible combined exponent
// range (subnormal × subnormal, down to 2^-24 × 2^-24 = 2^-48) sits well
// inside fp32's normal range (down to 2^-126). So unlike a general-purpose FP
// multiplier, there is no rounding step here — only correct normalization.
//
// Special-case priority (matches IEEE 754): NaN > invalid (0×inf) > inf >
// zero > normal/subnormal product. Any NaN input is propagated with its
// quiet bit forced (operand a's NaN takes priority over b's if both are
// NaN — an implementation choice IEEE 754 leaves open).

module fp16_mul (
    input  wire [15:0] a,
    input  wire [15:0] b,
    output reg  [31:0] result
);

    // ── decode ────────────────────────────────────────────────────────────────
    wire        sign_a = a[15],      sign_b = b[15];
    wire [4:0]  exp_a  = a[14:10],   exp_b  = b[14:10];
    wire [9:0]  frac_a = a[9:0],     frac_b = b[9:0];

    wire zero_a = (exp_a == 5'd0)  && (frac_a == 10'd0);
    wire zero_b = (exp_b == 5'd0)  && (frac_b == 10'd0);
    wire sub_a  = (exp_a == 5'd0)  && (frac_a != 10'd0);
    wire sub_b  = (exp_b == 5'd0)  && (frac_b != 10'd0);
    wire inf_a  = (exp_a == 5'd31) && (frac_a == 10'd0);
    wire inf_b  = (exp_b == 5'd31) && (frac_b == 10'd0);
    wire nan_a  = (exp_a == 5'd31) && (frac_a != 10'd0);
    wire nan_b  = (exp_b == 5'd31) && (frac_b != 10'd0);

    wire sign_r = sign_a ^ sign_b;

    // ── leading-zero count of each 10-bit fraction field ──────────────────────
    // Only meaningful when sub_a/sub_b is set (non-zero subnormal). Counts
    // zero bits before the first 1, MSB-first, so lz==0 means the leading 1
    // is already at bit 9.
    reg [3:0] lz_a, lz_b;
    integer i;
    always @* begin
        lz_a = 4'd10;
        for (i = 9; i >= 0; i = i - 1)
            if (frac_a[i] && lz_a == 4'd10) lz_a = 9 - i;
        lz_b = 4'd10;
        for (i = 9; i >= 0; i = i - 1)
            if (frac_b[i] && lz_b == 4'd10) lz_b = 9 - i;
    end

    // ── normalize each operand to (Q1.10 significand, unbiased exponent) ──────
    reg [10:0]       sig_a, sig_b;
    reg signed [7:0] exp_a_n, exp_b_n;

    always @* begin
        if (sub_a) begin
            sig_a   = {1'b1, (frac_a << (lz_a + 1'b1))};
            exp_a_n = -15 - lz_a;             // = -14 - (lz_a+1)
        end else begin
            sig_a   = {1'b1, frac_a};
            exp_a_n = exp_a - 8'sd15;
        end

        if (sub_b) begin
            sig_b   = {1'b1, (frac_b << (lz_b + 1'b1))};
            exp_b_n = -15 - lz_b;
        end else begin
            sig_b   = {1'b1, frac_b};
            exp_b_n = exp_b - 8'sd15;
        end
    end

    // ── significand multiply + exponent add ────────────────────────────────────
    wire [21:0]      sig_prod = sig_a * sig_b;      // Q2.20, value in [1.0, 4.0)
    wire signed [8:0] exp_sum  = exp_a_n + exp_b_n;

    // sig_prod[21] set  => product in [2,4): leading 1 at bit 21, 21 fraction bits
    // sig_prod[21] clear => product in [1,2): leading 1 at bit 20, 20 fraction bits
    wire [22:0] mantissa_norm = sig_prod[21] ? {sig_prod[20:0], 2'b00}
                                             : {sig_prod[19:0], 3'b000};
    wire signed [9:0] exp_unbiased = exp_sum + (sig_prod[21] ? 9'sd1 : 9'sd0);
    wire [9:0]        exp_biased   = exp_unbiased + 10'sd127;

    // ── special-value results ───────────────────────────────────────────────
    localparam [31:0] DEFAULT_QNAN = 32'h7FC0_0000;   // 0 × inf: no natural payload

    always @* begin
        if (nan_a)
            result = {sign_a, 8'hFF, 1'b1, frac_a, 12'b0};   // quiet + propagate a
        else if (nan_b)
            result = {sign_b, 8'hFF, 1'b1, frac_b, 12'b0};
        else if ((inf_a && zero_b) || (inf_b && zero_a))
            result = DEFAULT_QNAN;                            // invalid: 0 * inf
        else if (inf_a || inf_b)
            result = {sign_r, 8'hFF, 23'd0};
        else if (zero_a || zero_b)
            result = {sign_r, 31'd0};
        else
            result = {sign_r, exp_biased[7:0], mantissa_norm};
    end

endmodule
