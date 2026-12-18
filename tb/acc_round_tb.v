`timescale 1ns/1ps
// acc_round unit test: signed 93-bit fixed-point (LSB 2^-48) -> fp32 RNE,
// checked against acc_ref.vh's remainder-vs-half reference.
//   1. zero, ±1 LSB (2^-48), ±1.0, small exact integers
//   2. ties, both parities: exactly halfway between two fp32 values must go
//      to the even one; one LSB either side of the tie must not
//   3. rounding carry into the exponent (0x00FFFFFF.8 -> 2^24)
//   4. the largest magnitudes the format allows (near ±2^92)
//   5. 50000 random values with random magnitude (random leading-one
//      position, so every shift amount is exercised), both signs

module acc_round_tb;
    parameter W = 93, FRAC = 48;

    reg  signed [W-1:0] acc;
    wire [31:0]         result;

    acc_round #(.W(W), .FRAC(FRAC)) dut (.acc(acc), .result(result));

    `include "acc_ref.vh"

    integer errors, n, sh;
    reg signed [127:0] v;
    reg [127:0] r;
    reg [31:0] seed;

    task check;
        input signed [127:0] val;
        input [8*24-1:0] name;
        begin
            acc = val[W-1:0];
            #1;
            if (result !== ref_round(val)) begin
                if (errors < 20)
                    $display("FAIL %0s: acc=%h result=%08x expected=%08x",
                             name, acc, result, ref_round(val));
                errors = errors + 1;
            end
        end
    endtask

    localparam signed [127:0] ONE = 128'd1 << FRAC;   // 1.0

    initial begin
        errors = 0;

        // ── 1: zero, smallest step, exact integers ──────────────────────────
        check(0, "zero");
        check(1, "+2^-48");
        check(-1, "-2^-48");
        check(ONE, "+1.0");
        check(-ONE, "-1.0");
        check(ONE * 27, "27.0");
        check(-ONE * 65504, "-65504.0");
        if (result !== 32'hC77F_E000) begin   // independent sanity on the reference itself
            $display("FAIL reference sanity: -65504.0 -> %08x expected C77FE000", result);
            errors = errors + 1;
        end

        // ── 2: ties at 2^24 (fp32 spacing there is 2.0) ─────────────────────
        // 2^24 + 1 is halfway between 2^24 (even) and 2^24+2 (odd mantissa):
        // must round down. 2^24 + 3 is halfway between 2^24+2 (odd) and
        // 2^24+4 (even): must round up.
        check(ONE * (2**24 + 1), "tie -> even (down)");
        check(ONE * (2**24 + 3), "tie -> even (up)");
        check(ONE * (2**24 + 1) + 1, "just above tie");
        check(ONE * (2**24 + 1) - 1, "just below tie");
        check(-(ONE * (2**24 + 3)), "neg tie -> even");
        // same thing at the very bottom of the format: a tie whose dropped
        // bit is the 2^-48 LSB itself
        check((128'd1 << 24) + 1, "tie at LSB (down)");
        check((128'd1 << 24) + 3, "tie at LSB (up)");

        // ── 3: rounding carries into the exponent ───────────────────────────
        check((128'hFF_FFFF << 1) + 1, "0xFFFFFF.1 -> 2^24");
        check(-((128'hFF_FFFF << 1) + 1), "neg carry");
        check((128'hFF_FFFF << 40) | (128'd1 << 39), "carry high");

        // ── 4: largest magnitudes the 93-bit format holds ───────────────────
        check((128'd1 << (W-1)) - 1, "max positive");
        check(-((128'd1 << (W-1)) - 1), "max negative");

        // ── 5: random values, random magnitude ──────────────────────────────
        seed = 32'hACC0_0001;
        for (n = 0; n < 50000; n = n + 1) begin
            // $random(seed) advances seed in place; {} makes it unsigned
            r = {$random(seed), $random(seed), $random(seed)};
            sh = {$random(seed)} % (W - 1);               // leading-one position
            r = r & ((128'd1 << (sh + 1)) - 1);
            v = ($random(seed) & 1) ? -$signed(r) : $signed(r);
            check(v, "random");
        end

        $display("────────────────────────────────────────");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
