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

        $display("────────────────────────────────────────");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
