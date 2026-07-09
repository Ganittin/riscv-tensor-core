`timescale 1ns/1ps
module ecc_secded_tb;
    parameter DATA_W = 16, CODE_W = 22, HFIELD = 21;

    reg  [CODE_W-1:0] codeword;
    wire [DATA_W-1:0] data_out;
    wire corrected, uncorrectable;

    ecc_decode_word #(.DATA_W(DATA_W), .CODE_W(CODE_W)) dut (
        .codeword(codeword), .data_out(data_out),
        .corrected(corrected), .uncorrectable(uncorrectable)
    );

    integer errors;
    reg [HFIELD:1] hfield_ref;
    reg [CODE_W-1:0] clean_cw;
    reg [DATA_W-1:0] test_data;

    // mirrors rtl/ecc_secded.v's position layout — builds a clean codeword
    // from DATA_W data bits so this tb can drive known-good + deliberately
    // corrupted inputs at the dut
    task encode;
        input [DATA_W-1:0] data_in;
        integer j, pw, dpos;
        reg group_xor;
        begin
            dpos = 0;
            for (j = 1; j <= HFIELD; j = j+1) begin
                if ((j & (j-1)) != 0) begin
                    hfield_ref[j] = data_in[dpos];
                    dpos = dpos + 1;
                end else
                    hfield_ref[j] = 1'b0;
            end
            for (pw = 1; pw <= HFIELD; pw = pw*2) begin
                group_xor = 1'b0;
                for (j = 1; j <= HFIELD; j = j+1)
                    if ((j & pw) != 0 && j != pw) group_xor = group_xor ^ hfield_ref[j];
                hfield_ref[pw] = group_xor;
            end
            clean_cw = {hfield_ref, ^hfield_ref};
        end
    endtask

    initial begin
        errors = 0;
        test_data = 16'hACE5;
        encode(test_data);

        // test 1: clean codeword decodes cleanly
        codeword = clean_cw;
        #1;
        if (data_out !== test_data || corrected !== 1'b0 || uncorrectable !== 1'b0) begin
            $display("FAIL test1 (clean): data=%04x expected=%04x corrected=%b uncorrectable=%b",
                      data_out, test_data, corrected, uncorrectable);
            errors = errors + 1;
        end else
            $display("test1 (clean): data=%04x corrected=0 uncorrectable=0 OK", data_out);

        // test 2: single-bit flip on a data-carrying position (bit 3, not a power of two)
        codeword = clean_cw ^ (22'd1 << 3);
        #1;
        if (data_out !== test_data || corrected !== 1'b1 || uncorrectable !== 1'b0) begin
            $display("FAIL test2 (1-bit data flip): data=%04x expected=%04x corrected=%b uncorrectable=%b",
                      data_out, test_data, corrected, uncorrectable);
            errors = errors + 1;
        end else
            $display("test2 (1-bit flip on data position 3): corrected, data=%04x OK", data_out);

        // test 3: single-bit flip on a parity position (bit 4, a power of two)
        codeword = clean_cw ^ (22'd1 << 4);
        #1;
        if (data_out !== test_data || corrected !== 1'b1 || uncorrectable !== 1'b0) begin
            $display("FAIL test3 (1-bit parity flip): data=%04x expected=%04x corrected=%b uncorrectable=%b",
                      data_out, test_data, corrected, uncorrectable);
            errors = errors + 1;
        end else
            $display("test3 (1-bit flip on parity position 4): corrected, data=%04x OK", data_out);

        // test 4: single-bit flip on the overall-parity bit itself (bit 0) -> data unaffected
        codeword = clean_cw ^ 22'd1;
        #1;
        if (data_out !== test_data || corrected !== 1'b1 || uncorrectable !== 1'b0) begin
            $display("FAIL test4 (overall-parity flip): data=%04x expected=%04x corrected=%b uncorrectable=%b",
                      data_out, test_data, corrected, uncorrectable);
            errors = errors + 1;
        end else
            $display("test4 (1-bit flip on overall-parity bit): corrected, data=%04x OK", data_out);

        // test 5: two-bit flip (positions 3 and 5, both data positions) -> uncorrectable
        codeword = clean_cw ^ (22'd1 << 3) ^ (22'd1 << 5);
        #1;
        if (corrected !== 1'b0 || uncorrectable !== 1'b1) begin
            $display("FAIL test5 (2-bit flip): corrected=%b uncorrectable=%b expected corrected=0 uncorrectable=1",
                      corrected, uncorrectable);
            errors = errors + 1;
        end else
            $display("test5 (2-bit flip on positions 3,5): uncorrectable=1 OK");

        $display("────────────────────────────────────────");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
