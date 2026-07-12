// ── MAC cell testbench ────────────────────────────────────────────────────────
// Tests:
//   1. basic accumulation: acc = sum(a[k] * b[k]) over k steps (fp16 x fp16 -> fp32)
//   2. clear between tiles: acc resets, new tile accumulates cleanly
//   3. en=0: accumulator holds, no update
//   4. async reset: acc zeros (+0.0) immediately
//
// All test values are small integers -- exactly representable in fp16, and
// their fp32 accumulation is exact (well within fp32's 24-bit exact-integer
// range) -- so expected values can be compared bit-exact against
// real_to_fp32(<integer>) without worrying about rounding.

`timescale 1ns/1ps
`include "fp_test_utils.vh"

module mac_cell_tb;

    parameter DATA_W = 16;
    parameter ACC_W  = 32;
    parameter CLK_PERIOD = 10;  // 10ns = 100MHz

    reg                 clk, rst_n, clear, en;
    reg  [DATA_W-1:0]   a, b;
    wire [ACC_W-1:0]    acc;

    mac_cell #(.DATA_W(DATA_W), .ACC_W(ACC_W)) dut (
        .clk(clk), .rst_n(rst_n), .clear(clear), .en(en),
        .a(a), .b(b), .acc(acc)
    );

    // clock
    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // expected accumulator (reference model, in real arithmetic)
    real    expected;
    integer errors;
    integer k;

    task tick;
        input real ta, tb;
        input       ten;
        begin
            a = real_to_fp16(ta); b = real_to_fp16(tb); en = ten; clear = 0;
            @(posedge clk); #1;
        end
    endtask

    initial begin
        $dumpfile("mac_cell.vcd");
        $dumpvars(0, mac_cell_tb);

        errors   = 0;
        rst_n    = 0; clear = 0; en = 0; a = 0; b = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1;

        // ── test 1: accumulate k=0..7, a=k+1, b=2 ───────────────────────────
        $display("\n── test 1: basic accumulation ──");
        expected = 0.0;
        for (k = 0; k < 8; k = k+1) begin
            tick(k+1, 2, 1);
            expected = expected + (k+1)*2;
            if (acc !== real_to_fp32(expected)) begin
                $display("FAIL k=%0d: acc=%h(%g) expected=%g", k, acc, fp32_to_real(acc), expected);
                errors = errors + 1;
            end else
                $display("  k=%0d  a=%0d b=2  product=%0d  acc=%g  OK",
                         k, k+1, (k+1)*2, fp32_to_real(acc));
        end

        // ── test 2: clear between tiles ──────────────────────────────────────
        $display("\n── test 2: tile boundary clear ──");
        clear = 1; en = 0; @(posedge clk); #1; clear = 0;
        if (acc !== 32'h0000_0000) begin
            $display("FAIL after clear: acc=%h expected=+0.0", acc);
            errors = errors + 1;
        end else
            $display("  clear fired, acc=%g  OK", fp32_to_real(acc));

        // new tile: a=3, b=3, three steps → expected = 27
        expected = 0.0;
        for (k = 0; k < 3; k = k+1) begin
            tick(3, 3, 1);
            expected = expected + 9;
        end
        if (acc !== real_to_fp32(expected)) begin
            $display("FAIL new tile: acc=%g expected=%g", fp32_to_real(acc), expected);
            errors = errors + 1;
        end else
            $display("  new tile acc=%g  OK", fp32_to_real(acc));

        // ── test 3: en=0 holds accumulator ───────────────────────────────────
        $display("\n── test 3: en=0 holds ──");
        begin
            reg [ACC_W-1:0] held;
            held = acc;
            tick(99, 99, 0);   // big operands, but en=0
            tick(99, 99, 0);
            if (acc !== held) begin
                $display("FAIL en=0 didn't hold: acc=%g expected=%g", fp32_to_real(acc), fp32_to_real(held));
                errors = errors + 1;
            end else
                $display("  acc held at %g across 2 disabled cycles  OK", fp32_to_real(acc));
        end

        // ── test 4: async reset ───────────────────────────────────────────────
        $display("\n── test 4: async reset ──");
        rst_n = 0; #3;   // mid-cycle, not on edge
        if (acc !== 32'h0000_0000) begin
            $display("FAIL async reset: acc=%h expected=+0.0", acc);
            errors = errors + 1;
        end else
            $display("  async reset mid-cycle, acc=%g  OK", fp32_to_real(acc));
        @(posedge clk); #1;
        rst_n = 1;

        // ── summary ───────────────────────────────────────────────────────────
        $display("\n────────────────────────────────");
        if (errors == 0)
            $display("ALL TESTS PASSED");
        else
            $display("%0d TEST(S) FAILED", errors);
        $display("────────────────────────────────\n");

        $finish;
    end

endmodule
