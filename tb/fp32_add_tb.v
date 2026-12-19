// ── fp32_add unit testbench ───────────────────────────────────────────────────
// Reference values are derived from the IEEE 754 definition directly (exact
// sum vs. the two nearest representable neighbors, applying round-to-nearest-
// even by hand), NOT by tracing the DUT's own bit manipulation -- otherwise a
// conceptual mistake in the RTL would just get repeated in the "expected"
// value and the test would pass vacuously. Where real_to_fp32 is used to
// build an expected value, the real argument is always an exactly-
// representable fp32 value (a clean power of two or a simple sum of two),
// so its zero-rounding truncation is safe.

`timescale 1ns/1ps
`include "fp_test_utils.vh"

module fp32_add_tb;

    reg  [31:0] a, b;
    wire [31:0] result;
    integer     errors;

    fp32_add dut (.a(a), .b(b), .result(result));

    task check;
        input [31:0] ta, tb_;
        input [31:0] texpected;
        input [255:0] name;
        begin
            a = ta; b = tb_; #1;
            if (result !== texpected) begin
                $display("FAIL %0s: a=%h(%g) b=%h(%g) result=%h(%g) expected=%h(%g)",
                          name, ta, fp32_to_real(ta), tb_, fp32_to_real(tb_),
                          result, fp32_to_real(result), texpected, fp32_to_real(texpected));
                errors = errors + 1;
            end else
                $display("  %0s: a=%h(%g) b=%h(%g) -> result=%h(%g)  OK",
                          name, ta, fp32_to_real(ta), tb_, fp32_to_real(tb_),
                          result, fp32_to_real(result));
        end
    endtask

    reg [31:0] nan_in;

    initial begin
        errors = 0;

        $display("\n── fp32_add: normal, no rounding needed ──");
        check(real_to_fp32(2.0), real_to_fp32(3.0), real_to_fp32(5.0),  "2.0 + 3.0 = 5.0");
        check(real_to_fp32(5.0), real_to_fp32(-2.0), real_to_fp32(3.0), "5.0 + -2.0 = 3.0");
        check(real_to_fp32(2.0), real_to_fp32(0.5),  real_to_fp32(2.5), "2.0 + 0.5 = 2.5 (nonzero ediff, exact)");
        check(real_to_fp32(-2.0), real_to_fp32(-3.0), real_to_fp32(-5.0), "-2.0 + -3.0 = -5.0 (same sign, negative)");

        $display("\n── fp32_add: zero ──");
        check(real_to_fp32(5.0), 32'h0000_0000, real_to_fp32(5.0), "5.0 + +0 = 5.0");
        check(32'h0000_0000, real_to_fp32(5.0), real_to_fp32(5.0), "+0 + 5.0 = 5.0");
        check(32'h8000_0000, 32'h8000_0000, 32'h8000_0000, "-0 + -0 = -0");
        check(32'h0000_0000, 32'h8000_0000, 32'h0000_0000, "+0 + -0 = +0");
        check(real_to_fp32(5.0), real_to_fp32(-5.0), 32'h0000_0000, "5.0 + -5.0 = +0 (cancellation forces +0)");
        check(real_to_fp32(-5.0), real_to_fp32(5.0), 32'h0000_0000, "-5.0 + 5.0 = +0 (cancellation forces +0)");

        $display("\n── fp32_add: infinity / NaN ──");
        check(32'h7F80_0000, real_to_fp32(3.0), 32'h7F80_0000, "+inf + 3.0 = +inf");
        check(32'hFF80_0000, real_to_fp32(3.0), 32'hFF80_0000, "-inf + 3.0 = -inf");
        check(32'h7F80_0000, 32'h7F80_0000,     32'h7F80_0000, "+inf + +inf = +inf");
        check(32'h7F80_0000, 32'hFF80_0000,     32'h7FC0_0000, "+inf + -inf = NaN (invalid)");
        nan_in = 32'h7FC0_0005;
        check(nan_in, real_to_fp32(3.0), {nan_in[31], 8'hFF, nan_in[22:0] | 23'h40_0000}, "NaN(a) + 3.0 -> NaN(a)");
        nan_in = 32'h7FC00007;
        check(real_to_fp32(3.0), nan_in, {nan_in[31], 8'hFF, nan_in[22:0] | 23'h40_0000}, "3.0 + NaN(b) -> NaN(b)");

        $display("\n── fp32_add: catastrophic cancellation (renormalize left-shift) ──");
        check(real_to_fp32(1.0 + 2.0**-23), real_to_fp32(-1.0), real_to_fp32(2.0**-23),
              "(1+2^-23) - 1 = 2^-23 (same exponent, deep cancellation)");

        $display("\n── fp32_add: round-to-nearest-even, non-tie ──");
        check(real_to_fp32(1.0), real_to_fp32(2.0**-25), real_to_fp32(1.0),
              "1.0 + 0.25*ULP -> rounds down, stays 1.0");
        check(real_to_fp32(1.0), real_to_fp32(2.0**-24 + 2.0**-25), real_to_fp32(1.0 + 2.0**-23),
              "1.0 + 0.75*ULP -> rounds up to 1.0+2^-23");

        $display("\n── fp32_add: round-to-nearest-even, exact tie ──");
        check(real_to_fp32(1.0), real_to_fp32(2.0**-24), real_to_fp32(1.0),
              "1.0 + 0.5*ULP (exact tie), mantissa=0 (even) -> stays 1.0");
        check(real_to_fp32(1.0 + 2.0**-23), real_to_fp32(2.0**-24), real_to_fp32(1.0 + 2.0**-22),
              "(1+2^-23) + 0.5*ULP (exact tie), mantissa=1 (odd) -> rounds up to mantissa=2");

        // 1.5 has an even mantissa; ULP = 2^-23, so 2^-24 is exactly half of it.
        // Regression: sticky used to be applied only after the subtract, so
        // "just past the tie" was rounded as if it were just short of it.
        $display("\n── fp32_add: subtracting around a tie ──");
        check(32'h3FC0_0000, 32'hB380_0000, 32'h3FC0_0000, "1.5 - 0.5*ULP (tie) -> even");
        check(32'h3FC0_0000, 32'hB380_0001, 32'h3FBF_FFFF, "1.5 - just over 0.5*ULP -> down");
        check(32'hB380_0001, 32'h3FC0_0000, 32'h3FBF_FFFF, "same, operands swapped");
        check(32'h3FC0_0000, 32'hB37F_FFFF, 32'h3FC0_0000, "1.5 - just under 0.5*ULP");

        // Regression: zero decodes as 1.0*2^-127, which used to cancel this
        // one subnormal (2^-127) when the signs differed.
        $display("\n── fp32_add: zero + subnormal 2^-127 ──");
        check(32'h0000_0000, 32'h8040_0000, 32'h8040_0000, "+0 + -2^-127");
        check(32'h8040_0000, 32'h0000_0000, 32'h8040_0000, "-2^-127 + +0");
        check(32'h8000_0000, 32'h0040_0000, 32'h0040_0000, "-0 + 2^-127");
        check(32'h0040_0000, 32'h8000_0000, 32'h0040_0000, "2^-127 + -0");

        $display("\n── fp32_add: subnormal ──");
        check(32'h0000_0001, 32'h0000_0001, 32'h0000_0002,
              "smallest subnormal + smallest subnormal = 2x (subnormal, exact)");
        check(32'h007F_FFFF, 32'h0000_0001, 32'h0080_0000,
              "largest subnormal + smallest subnormal = smallest normal (graduation)");

        $display("\n── fp32_add: overflow ──");
        check(real_to_fp32((2.0-2.0**-23)*(2.0**127)), real_to_fp32((2.0-2.0**-23)*(2.0**127)), 32'h7F80_0000,
              "max_normal + max_normal -> +inf (overflow)");

        $display("\n────────────────────────────────");
        if (errors == 0) $display("ALL TESTS PASSED");
        else              $display("%0d TEST(S) FAILED", errors);
        $display("────────────────────────────────\n");
        $finish;
    end

endmodule
