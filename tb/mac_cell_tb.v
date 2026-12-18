// ── MAC cell testbench ────────────────────────────────────────────────────────
// Tests:
//   1. basic accumulation: acc = sum(a[k] * b[k]) over k steps (fp16 x fp16 -> fp32)
//   2. clear between tiles: acc resets, new tile accumulates cleanly
//   3. en=0: accumulator holds, no update
//   4. async reset: acc zeros (+0.0) immediately
//   5. exactness: 2^30 + 1 - 2^30 = 1.0 (a per-step fp32 accumulator gives 0)
//   6. 3000 random dot products (full fp16 range incl. subnormals, both
//      signs), acc checked every step against acc_ref.vh's exact integer
//      sum rounded once
//   7. inf/NaN: payload propagation + stickiness, inf + finite, inf + -inf
//      invalid, 0 * inf invalid, clear resets the side state
//
// Tests 1-4 use small integers -- exact in fp16 and in any accumulator -- so
// they compare bit-exact against real_to_fp32(<integer>). Tests 5-6 are where
// the wide accumulator differs from per-step fp32 rounding.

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

    `include "acc_ref.vh"

    task tick_raw;   // raw fp16 bit patterns, en=1
        input [15:0] ta, tb;
        begin
            a = ta; b = tb; en = 1; clear = 0;
            @(posedge clk); #1;
        end
    endtask

    task do_clear;
        begin
            clear = 1; en = 0; @(posedge clk); #1; clear = 0;
        end
    endtask

    task expect_acc;
        input [31:0] want;
        input [8*32-1:0] name;
        begin
            if (acc !== want) begin
                $display("FAIL %0s: acc=%h expected=%h", name, acc, want);
                errors = errors + 1;
            end else
                $display("  %0s: %h  OK", name, acc);
        end
    endtask

    // random finite fp16, exponent field uniform over 0..30 so subnormals
    // (e=0) and the largest values come up as often as anything else;
    // 1 in 16 is an exact zero
    // (a task, not a function: it has to advance the caller's seed)
    task rand_fp16;
        inout  [31:0] seed;
        output [15:0] h;
        reg    [31:0] r;
        begin
            r = $random(seed);
            if (r[3:0] == 0)
                h = {r[4], 15'd0};
            else
                h = {r[4], 5'({r[31:16]} % 31), r[14:5]};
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

        // ── test 5: exact accumulation (the point of the wide accumulator) ───
        // 2^30 + 1 - 2^30: a per-step fp32 accumulator rounds 2^30 + 1 back
        // to 2^30 (fp32 spacing at 2^30 is 128) and ends at 0; the exact sum
        // is 1.0, rounded once.
        $display("\n── test 5: exact sum, rounded once ──");
        do_clear;
        tick_raw(16'h7800, 16'h7800);   //  32768 *  32768 =  2^30
        tick_raw(16'h3C00, 16'h3C00);   //      1 *      1 =  1
        tick_raw(16'hF800, 16'h7800);   // -32768 *  32768 = -2^30
        if (acc !== 32'h3F80_0000) begin
            $display("FAIL 2^30 + 1 - 2^30: acc=%h(%g) expected 1.0 (per-step fp32 would give 0)",
                     acc, fp32_to_real(acc));
            errors = errors + 1;
        end else
            $display("  2^30 + 1 - 2^30 = %g  OK (per-step fp32 would give 0)", fp32_to_real(acc));

        // ── test 6: random dot products vs exact reference ───────────────────
        // 3000 sequences of 1..64 random finite fp16 pairs (incl. subnormals,
        // zeros, both signs, the full exponent range), acc checked after
        // EVERY step against acc_ref.vh: exact integer sum, rounded once.
        $display("\n── test 6: random dot products vs exact reference ──");
        begin : random_dots
            integer s, step, len, rnd_errors;
            reg [31:0] seed;
            reg [15:0] ra, rb;
            reg signed [127:0] exact;
            seed = 32'h00D0_7001;
            rnd_errors = 0;
            for (s = 0; s < 3000; s = s + 1) begin
                do_clear;
                exact = 0;
                len = 1 + {$random(seed)} % 64;
                for (step = 0; step < len; step = step + 1) begin
                    rand_fp16(seed, ra);
                    rand_fp16(seed, rb);
                    tick_raw(ra, rb);
                    exact = exact + ref_prod(ra, rb);
                    if (acc !== ref_round(exact)) begin
                        if (rnd_errors < 5)
                            $display("FAIL seq %0d step %0d (%h*%h): acc=%h expected=%h",
                                     s, step, ra, rb, acc, ref_round(exact));
                        rnd_errors = rnd_errors + 1;
                    end
                end
            end
            if (rnd_errors == 0)
                $display("  3000 random sequences, every step exact-then-rounded  OK");
            errors = errors + rnd_errors;
        end

        // ── test 7: inf/NaN — same rules as the old per-step fp32 adder ──────
        $display("\n── test 7: inf/NaN side state ──");
        // 7a: NaN payload propagates (quieted) and sticks; a later NaN
        //     doesn't replace it (accumulator NaN takes priority)
        do_clear;
        tick_raw(16'h4100, 16'h4000);   // 2.5 * 2
        tick_raw(16'h7C01, 16'h3C00);   // sNaN(payload 1) * 1
        tick_raw(16'h3C00, 16'h3C00);
        tick_raw(16'hFE02, 16'h3C00);   // a different NaN
        expect_acc(32'h7FC0_1000, "7a NaN payload sticks");
        // 7b: +inf, finite doesn't disturb it, then -inf -> invalid (default
        //     qNaN), then a payload NaN doesn't override that
        do_clear;
        tick_raw(16'h7C00, 16'h3C00);   // +inf
        expect_acc(32'h7F80_0000, "7b +inf");
        tick_raw(16'h4000, 16'h4000);
        expect_acc(32'h7F80_0000, "7b +inf + finite");
        tick_raw(16'hFC00, 16'h3C00);   // -inf
        expect_acc(32'h7FC0_0000, "7b +inf + -inf");
        tick_raw(16'h7C05, 16'h3C00);
        expect_acc(32'h7FC0_0000, "7b invalid then NaN");
        // 7c: 0 * inf is invalid
        do_clear;
        tick_raw(16'h0000, 16'h7C00);
        expect_acc(32'h7FC0_0000, "7c 0 * inf");
        // 7d: -inf, then clear really clears the side state too
        do_clear;
        tick_raw(16'hFC00, 16'h4000);
        expect_acc(32'hFF80_0000, "7d -inf");
        do_clear;
        expect_acc(32'h0000_0000, "7d clear after inf");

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
