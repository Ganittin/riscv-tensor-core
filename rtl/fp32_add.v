// ── FP32 + FP32 → FP32 adder ────────────────────────────────────────────────
// IEEE 754 single-precision add, round-to-nearest-even, full subnormal
// support on both inputs and the result (gradual underflow), combinational,
// single cycle. Unlike fp16_mul this is NOT exact -- alignment shifting and
// cancellation genuinely lose information, so real rounding logic is needed.
//
// Standard 1-guard + 1-sticky-bit scheme (3 total extra low bits kept during
// alignment; 2 of the 3 just feed the sticky OR -- this is the textbook
// minimum sufficient for correctly-rounded add/subtract: any information lost
// to cancellation only happens when the exponent difference is small, and in
// that regime nothing is shifted out during alignment in the first place, so
// the guard+sticky bits always see everything they need to see).
//
// Special-case priority (matches IEEE 754): NaN > invalid (inf + -inf) > inf
// > zero > general add/subtract. Subnormal inputs are normalized the same
// way fp16_mul.v normalizes subnormal operands (leading-zero shift into an
// implicit-1 form with an extended, unbiased exponent) so the alignment path
// below can treat every finite nonzero operand uniformly.

module fp32_add (
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] result
);

    localparam [31:0] DEFAULT_QNAN = 32'h7FC0_0000;
    localparam EXT_W = 27;   // 24-bit significand + 3 alignment bits (G + 2 sticky-feed)

    // ── decode ────────────────────────────────────────────────────────────────
    wire        sign_a = a[31],     sign_b = b[31];
    wire [7:0]  exp_a  = a[30:23],  exp_b  = b[30:23];
    wire [22:0] frac_a = a[22:0],   frac_b = b[22:0];

    wire zero_a = (exp_a == 8'd0)   && (frac_a == 23'd0);
    wire zero_b = (exp_b == 8'd0)   && (frac_b == 23'd0);
    wire sub_a  = (exp_a == 8'd0)   && (frac_a != 23'd0);
    wire sub_b  = (exp_b == 8'd0)   && (frac_b != 23'd0);
    wire inf_a  = (exp_a == 8'd255) && (frac_a == 23'd0);
    wire inf_b  = (exp_b == 8'd255) && (frac_b == 23'd0);
    wire nan_a  = (exp_a == 8'd255) && (frac_a != 23'd0);
    wire nan_b  = (exp_b == 8'd255) && (frac_b != 23'd0);

    // ── leading-zero count of each 23-bit fraction (subnormal normalize) ──────
    reg [4:0] lz_a, lz_b;
    integer   i;
    always @* begin
        lz_a = 23;
        for (i = 22; i >= 0; i = i - 1)
            if (frac_a[i] && lz_a == 23) lz_a = 22 - i;
        lz_b = 23;
        for (i = 22; i >= 0; i = i - 1)
            if (frac_b[i] && lz_b == 23) lz_b = 22 - i;
    end

    // ── normalize each operand to (Q1.23 significand, wide unbiased exponent) ─
    reg [23:0] sig_a, sig_b;
    integer    exp_a_n, exp_b_n;
    always @* begin
        if (sub_a) begin
            sig_a   = {1'b1, (frac_a << (lz_a + 1))};
            exp_a_n = -126 - (lz_a + 1);
        end else begin
            sig_a   = {1'b1, frac_a};
            exp_a_n = exp_a - 127;
        end
        if (sub_b) begin
            sig_b   = {1'b1, (frac_b << (lz_b + 1))};
            exp_b_n = -126 - (lz_b + 1);
        end else begin
            sig_b   = {1'b1, frac_b};
            exp_b_n = exp_b - 127;
        end
    end

    // ── order operands by magnitude ───────────────────────────────────────────
    reg         a_ge_b;
    reg         big_sign, small_sign;
    reg [23:0]  big_sig, small_sig;
    integer     big_exp, small_exp;
    always @* begin
        a_ge_b = (exp_a_n != exp_b_n) ? (exp_a_n > exp_b_n) : (sig_a >= sig_b);
        if (a_ge_b) begin
            big_sign = sign_a; big_sig = sig_a; big_exp = exp_a_n;
            small_sign = sign_b; small_sig = sig_b; small_exp = exp_b_n;
        end else begin
            big_sign = sign_b; big_sig = sig_b; big_exp = exp_b_n;
            small_sign = sign_a; small_sig = sig_a; small_exp = exp_a_n;
        end
    end

    // ── align: shift small operand right by the exponent gap ─────────────────
    integer            ediff;
    reg [EXT_W-1:0]     big_al, small_al;
    reg                 align_sticky;
    always @* begin
        ediff  = big_exp - small_exp;          // always >= 0 by construction
        big_al = {big_sig, 3'b000};
        if (ediff >= EXT_W) begin
            small_al     = {EXT_W{1'b0}};
            align_sticky = 1'b1;               // small operand entirely below the ULP
        end else if (ediff == 0) begin
            small_al     = {small_sig, 3'b000};
            align_sticky = 1'b0;
        end else begin
            small_al     = ({small_sig, 3'b000}) >> ediff;
            align_sticky = |(({small_sig, 3'b000}) & ({EXT_W{1'b1}} >> (EXT_W - ediff)));
        end
    end

    // ── add or subtract magnitudes ────────────────────────────────────────────
    // big_al >= small_al always holds post-alignment (big has >= exponent, or
    // equal exponent with >= significand), so subtraction never borrows.
    //
    // The sticky bit goes into the small operand's LSB *before* the add/sub, not
    // just into the rounding afterwards. Bits lost in alignment mean "small is
    // slightly more than small_al", so when subtracting, the true result is
    // slightly LESS than big_al - small_al. Applying sticky only afterwards says
    // "slightly more", which rounds the wrong way next to a tie.
    wire [EXT_W-1:0] small_st = small_al | align_sticky;
    wire        same_sign = (big_sign == small_sign);
    wire [EXT_W:0] sum_ext = same_sign ? (big_al + small_st) : (big_al - small_st);
    wire        exact_zero = !same_sign && (sum_ext == 0);

    // ── normalize: find leading one, shift so it lands at bit(EXT_W-1) ────────
    // Explicit `found` flag rather than an overloaded sentinel value: bit
    // index EXT_W (the real carry-out position) is itself a legitimate result,
    // so a "lead_pos == EXT_W means not found yet" sentinel scheme silently
    // collides with that case and lets a lower set bit clobber the real answer.
    reg [4:0] lead_pos;   // 0..EXT_W
    reg       lead_found;
    integer   j;          // own loop var -- sharing `i` with the lz_a/lz_b block above corrupted this scan
    always @* begin
        lead_pos   = 0;
        lead_found = 1'b0;
        for (j = EXT_W; j >= 0; j = j - 1)
            if (sum_ext[j] && !lead_found) begin
                lead_pos   = j;
                lead_found = 1'b1;
            end
    end

    reg [EXT_W-1:0] norm27;
    reg             norm_extra_sticky;   // bit shifted out when lead_pos==EXT_W
    integer         exp_adj;
    always @* begin
        if (lead_pos == EXT_W) begin              // carry out of addition
            norm27            = sum_ext[EXT_W:1];
            norm_extra_sticky = sum_ext[0];
            exp_adj           = 1;
        end else if (lead_pos == EXT_W - 1) begin  // already normalized
            norm27            = sum_ext[EXT_W-1:0];
            norm_extra_sticky = 1'b0;
            exp_adj           = 0;
        end else begin                             // cancellation: shift left
            norm27            = sum_ext[EXT_W-1:0] << (EXT_W - 1 - lead_pos);
            norm_extra_sticky = 1'b0;
            exp_adj           = lead_pos - (EXT_W - 1);
        end
    end

    wire        result_sign  = exact_zero ? 1'b0 : big_sign;
    wire        pre_sticky   = align_sticky | norm_extra_sticky;
    integer     exp_candidate;
    integer     biased_candidate;
    always @* begin
        exp_candidate    = big_exp + exp_adj;
        biased_candidate = exp_candidate + 127;
    end

    // ── round-to-nearest-even + encode ────────────────────────────────────────
    reg [22:0] mant_candidate;
    reg        guard, sticky_final, round_up;
    reg [23:0] mant_rounded;     // 1 extra bit to catch rounding carry-out

    reg [22:0] mant2_candidate;
    reg        guard2, sticky2_final, round_up2;
    reg [23:0] mant2_rounded;
    integer    extra_shift;     // must be wide: 1-biased_candidate can exceed 31
                                 // for deep underflow, and the >=EXT_W compare
                                 // below must see the true value, not a wrapped one
    reg [EXT_W-1:0] shifted2;
    reg        shift2_sticky;

    always @* begin
        // NaN/inf must be checked before exact_zero: the decode/align datapath
        // treats every operand "as if normal" regardless of class, so an
        // inf+(-inf) pair can coincidentally produce sum_ext==0 in that bogus
        // arithmetic and must not be allowed to preempt the real special case.
        // Zero operands must come before it too: zero decodes as 1.0 * 2^-127,
        // which exactly cancels the subnormal 2^-127 of the opposite sign.
        if (nan_a) begin
            result = {sign_a, 8'hFF, frac_a | 23'h40_0000};   // quiet: force mantissa MSB
        end else if (nan_b) begin
            result = {sign_b, 8'hFF, frac_b | 23'h40_0000};
        end else if (inf_a && inf_b) begin
            result = (sign_a == sign_b) ? {sign_a, 8'hFF, 23'd0} : DEFAULT_QNAN;
        end else if (inf_a) begin
            result = a;
        end else if (inf_b) begin
            result = b;
        end else if (zero_a && zero_b) begin
            result = {(sign_a & sign_b), 31'd0};
        end else if (zero_a) begin
            result = b;
        end else if (zero_b) begin
            result = a;
        end else if (exact_zero) begin
            result = {1'b0, 31'd0};
        end else if (biased_candidate >= 255) begin
            result = {result_sign, 8'hFF, 23'd0};                 // overflow
        end else if (biased_candidate <= 0) begin
            // ── result is subnormal (or underflows to zero) ──────────────────
            extra_shift = 1 - biased_candidate;
            if (extra_shift >= EXT_W) begin
                shifted2      = {EXT_W{1'b0}};
                shift2_sticky = |norm27;
            end else if (extra_shift == 0) begin
                shifted2      = norm27;
                shift2_sticky = 1'b0;
            end else begin
                shifted2      = norm27 >> extra_shift;
                shift2_sticky = |(norm27 & ({EXT_W{1'b1}} >> (EXT_W - extra_shift)));
            end
            mant2_candidate = shifted2[25:3];
            guard2          = shifted2[2];
            sticky2_final   = shifted2[1] | shifted2[0] | shift2_sticky | pre_sticky;
            round_up2       = guard2 & (sticky2_final | mant2_candidate[0]);
            mant2_rounded   = mant2_candidate + round_up2;
            if (mant2_rounded[23])
                result = {result_sign, 8'd1, 23'd0};               // graduates to smallest normal
            else
                result = {result_sign, 8'd0, mant2_rounded[22:0]};
        end else begin
            // ── normal result ────────────────────────────────────────────────
            mant_candidate = norm27[25:3];
            guard          = norm27[2];
            sticky_final   = norm27[1] | norm27[0] | pre_sticky;
            round_up       = guard & (sticky_final | mant_candidate[0]);
            mant_rounded   = mant_candidate + round_up;
            if (mant_rounded[23]) begin
                if (biased_candidate + 1 >= 255)
                    result = {result_sign, 8'hFF, 23'd0};           // rounding overflow
                else
                    result = {result_sign, biased_candidate[7:0] + 8'd1, 23'd0};
            end else begin
                result = {result_sign, biased_candidate[7:0], mant_rounded[22:0]};
            end
        end
    end

endmodule
