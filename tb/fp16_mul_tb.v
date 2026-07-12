// ── fp16_mul unit testbench ───────────────────────────────────────────────────
// Reference values come from tb/fp_test_utils.vh's real-based helpers, which
// decode/encode via `real` bit-rebiasing rather than the DUT's fixed-point
// significand multiply — an independent check, not a restatement of the RTL.
// Special-case (zero-sign, inf, NaN) expected values are written directly from
// the IEEE 754 definitions instead, since plain `real` arithmetic doesn't
// distinguish this project's specific NaN-payload-propagation convention.

`timescale 1ns/1ps
`include "fp_test_utils.vh"

module fp16_mul_tb;

    reg  [15:0] a, b;
    reg  [15:0] nan_in;
    wire [31:0] result;
    integer     errors;

    fp16_mul dut (.a(a), .b(b), .result(result));

    task check;
        input [15:0] ta, tb_;
        input [31:0] texpected;
        input [255:0] name;
        begin
            a = ta; b = tb_; #1;
            if (result !== texpected) begin
                $display("FAIL %0s: a=%h b=%h result=%h expected=%h",
                          name, ta, tb_, result, texpected);
                errors = errors + 1;
            end else
                $display("  %0s: a=%h(%g) b=%h(%g) -> result=%h(%g)  OK",
                          name, ta, fp16_to_real(ta), tb_, fp16_to_real(tb_),
                          result, fp32_to_real(result));
        end
    endtask

    initial begin
        errors = 0;
        $display("\n── fp16_mul: normal x normal ──");
        check(real_to_fp16(2.0),  real_to_fp16(3.0),  real_to_fp32(6.0),   "2.0 * 3.0 = 6.0");
        check(real_to_fp16(1.5),  real_to_fp16(1.5),  real_to_fp32(2.25),  "1.5 * 1.5 = 2.25");
        check(real_to_fp16(-2.0), real_to_fp16(3.0),  real_to_fp32(-6.0),  "-2.0 * 3.0 = -6.0");
        check(real_to_fp16(-2.0), real_to_fp16(-3.0), real_to_fp32(6.0),   "-2.0 * -3.0 = 6.0 (sign)");
        check(real_to_fp16(65504.0), real_to_fp16(65504.0), real_to_fp32(65504.0*65504.0),
              "max_normal^2 (wide exponent/mantissa)");

        $display("\n── fp16_mul: zero ──");
        check(16'h0000, real_to_fp16(5.0), 32'h0000_0000, "+0 * 5.0 = +0");
        check(16'h8000, real_to_fp16(5.0), 32'h8000_0000, "-0 * 5.0 = -0 (sign)");
        check(16'h0000, 16'h8000,          32'h8000_0000, "+0 * -0 = -0 (sign)");

        $display("\n── fp16_mul: infinity ──");
        check(16'h7C00, real_to_fp16(3.0),  32'h7F80_0000, "+inf * 3.0 = +inf");
        check(16'hFC00, real_to_fp16(-3.0), 32'h7F80_0000, "-inf * -3.0 = +inf (sign)");
        check(16'h7C00, 16'hFC00,           32'hFF80_0000, "+inf * -inf = -inf (sign)");
        check(16'h0000, 16'h7C00,           32'h7FC0_0000, "+0 * +inf = NaN (invalid)");
        check(16'h8000, 16'h7C00,           32'h7FC0_0000, "-0 * +inf = NaN (invalid)");

        // expected NaN result is always {input's sign, all-1s exp, forced quiet
        // bit, input's own 10-bit fraction (payload+quiet-bit as encoded),
        // zero-padded} -- sliced straight from whichever operand is NaN, not
        // hand-typed, so the test can't repeat the same hex-derivation slip.
        $display("\n── fp16_mul: NaN propagation ──");
        nan_in = 16'h7E05;
        check(nan_in, real_to_fp16(3.0), {1'b0, 8'hFF, 1'b1, nan_in[9:0], 12'b0}, "NaN(a,payload5) * 3.0 -> NaN(a)");
        nan_in = 16'h7E07;
        check(real_to_fp16(3.0), nan_in, {1'b0, 8'hFF, 1'b1, nan_in[9:0], 12'b0}, "3.0 * NaN(b,payload7) -> NaN(b)");
        nan_in = 16'hFE05;
        check(nan_in, real_to_fp16(3.0), {1'b1, 8'hFF, 1'b1, nan_in[9:0], 12'b0}, "-NaN(a) * 3.0 -> -NaN(a), sign kept");
        nan_in = 16'h7E05;
        check(nan_in, 16'h7E07,           {1'b0, 8'hFF, 1'b1, nan_in[9:0], 12'b0}, "NaN(a) * NaN(b) -> NaN(a) wins");

        $display("\n── fp16_mul: subnormal ──");
        check(16'h0001, real_to_fp16(2.0), real_to_fp32(fp16_to_real(16'h0001) * 2.0),
              "smallest subnormal * 2.0 (subnormal x normal)");
        check(16'h0001, 16'h0001, real_to_fp32(fp16_to_real(16'h0001) * fp16_to_real(16'h0001)),
              "smallest subnormal * smallest subnormal");
        check(16'h03FF, 16'h03FF, real_to_fp32(fp16_to_real(16'h03FF) * fp16_to_real(16'h03FF)),
              "largest subnormal * largest subnormal");
        check(16'h0200, real_to_fp16(4.0), real_to_fp32(fp16_to_real(16'h0200) * 4.0),
              "mid subnormal (single leading zero) * 4.0");

        $display("\n────────────────────────────────");
        if (errors == 0) $display("ALL TESTS PASSED");
        else              $display("%0d TEST(S) FAILED", errors);
        $display("────────────────────────────────\n");
        $finish;
    end

endmodule
