`timescale 1ns/1ps
module fletcher32_tb;
    parameter WORDS = 16, WORD_W = 16;

    reg  [WORDS*WORD_W-1:0] row;
    wire [31:0] checksum;

    fletcher32 #(.WORDS(WORDS), .WORD_W(WORD_W)) dut (
        .row(row), .checksum(checksum)
    );

    integer i, errors;
    reg [31:0] s0_ref, s1_ref, expected, clean_checksum;

    task compute_ref;
        integer k;
        begin
            s0_ref = 0; s1_ref = 0;
            for (k = 0; k < WORDS; k = k+1) begin
                s0_ref = (s0_ref + row[k*WORD_W +: WORD_W]) % 65535;
                s1_ref = (s1_ref + s0_ref) % 65535;
            end
            expected = {s1_ref[15:0], s0_ref[15:0]};
        end
    endtask

    initial begin
        errors = 0;

        // test 1: known row (1,2,...,16)
        for (i = 0; i < WORDS; i = i+1) row[i*WORD_W +: WORD_W] = i + 1;
        #1; compute_ref;
        if (checksum !== expected) begin
            $display("FAIL test1 (row=1..16): checksum=%08x expected=%08x", checksum, expected);
            errors = errors + 1;
        end else
            $display("test1 (row=1..16): checksum=%08x OK", checksum);

        // test 2: single-bit corruption changes the checksum
        clean_checksum = checksum;
        row[3*WORD_W +: WORD_W] = row[3*WORD_W +: WORD_W] ^ 16'h0001;
        #1;
        if (checksum == clean_checksum) begin
            $display("FAIL test2: checksum unchanged after 1-bit corruption (%08x)", checksum);
            errors = errors + 1;
        end else
            $display("test2 (1-bit corruption on word 3): checksum changed %08x -> %08x OK",
                     clean_checksum, checksum);

        // test 3: all-zero row -> checksum should be 0
        for (i = 0; i < WORDS; i = i+1) row[i*WORD_W +: WORD_W] = 0;
        #1; compute_ref;
        if (checksum !== expected) begin
            $display("FAIL test3 (all-zero row): checksum=%08x expected=%08x", checksum, expected);
            errors = errors + 1;
        end else
            $display("test3 (all-zero row): checksum=%08x OK", checksum);

        // test 4: ones'-complement "negative zero" edge cases. An end-around-
        // carry implementation can land on 0xFFFF where `% 65535` gives 0 —
        // these rows drive s0 and/or s1 to exactly a multiple of 65535.
        //   4a: all words 0xFFFF (each word is itself ≡ 0)
        for (i = 0; i < WORDS; i = i+1) row[i*WORD_W +: WORD_W] = 16'hFFFF;
        #1; compute_ref;
        if (checksum !== expected) begin
            $display("FAIL test4a (all 0xFFFF): checksum=%08x expected=%08x", checksum, expected);
            errors = errors + 1;
        end else
            $display("test4a (all 0xFFFF): checksum=%08x OK", checksum);
        //   4b: s0 hits exactly 65535 after word 1, then stays a multiple of it
        for (i = 0; i < WORDS; i = i+1) row[i*WORD_W +: WORD_W] = 0;
        row[0*WORD_W +: WORD_W] = 16'hFFFE;
        row[1*WORD_W +: WORD_W] = 16'h0001;
        #1; compute_ref;
        if (checksum !== expected) begin
            $display("FAIL test4b (s0 wraps to 0): checksum=%08x expected=%08x", checksum, expected);
            errors = errors + 1;
        end else
            $display("test4b (s0 wraps to 0): checksum=%08x OK", checksum);
        //   4c: max-carry row (every add carries out) mixed with 0xFFFF
        for (i = 0; i < WORDS; i = i+1)
            row[i*WORD_W +: WORD_W] = (i % 2) ? 16'hFFFF : 16'hFFFE;
        #1; compute_ref;
        if (checksum !== expected) begin
            $display("FAIL test4c (carry-heavy): checksum=%08x expected=%08x", checksum, expected);
            errors = errors + 1;
        end else
            $display("test4c (carry-heavy): checksum=%08x OK", checksum);

        // test 5: 20000 random rows against the `% 65535` reference. Words
        // are biased toward 0x0000/0xFFFF/0xFFFE/0x0001 a quarter of the
        // time each so the wrap/negative-zero cases come up often, not just
        // at the 1-in-65535 rate uniform data would give.
        begin : random_rows
            integer n, w, sel, rnd_errors;
            reg [31:0] seed;
            seed = 32'h1234_5678;
            rnd_errors = 0;
            for (n = 0; n < 20000; n = n+1) begin
                for (w = 0; w < WORDS; w = w+1) begin
                    sel = $urandom(seed) % 8;
                    seed = seed + 1;
                    case (sel)
                        0: row[w*WORD_W +: WORD_W] = 16'h0000;
                        1: row[w*WORD_W +: WORD_W] = 16'hFFFF;
                        2: row[w*WORD_W +: WORD_W] = 16'hFFFE;
                        3: row[w*WORD_W +: WORD_W] = 16'h0001;
                        default: begin
                            row[w*WORD_W +: WORD_W] = $urandom(seed);
                            seed = seed + 1;
                        end
                    endcase
                end
                #1; compute_ref;
                if (checksum !== expected) begin
                    if (rnd_errors < 5)
                        $display("FAIL test5 row %0d: checksum=%08x expected=%08x", n, checksum, expected);
                    rnd_errors = rnd_errors + 1;
                end
            end
            if (rnd_errors == 0)
                $display("test5 (20000 random rows vs %% 65535 reference): OK");
            errors = errors + rnd_errors;
        end

        $display("────────────────────────────────────────");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
