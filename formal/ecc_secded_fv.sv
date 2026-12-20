// ── formal proof of ecc_secded.v ─────────────────────────────────────────────
// A testbench picks inputs. Here nobody does: `data` and `flips` are left
// free, and the solver must show the asserts hold for every value they could
// take, or produce one that breaks them. For ecc_decode_word that is all
// 65536 data words x all 254 ways to flip 0, 1 or 2 of the 22 bits.
//
// The decoder is combinational, so there is no time involved: one step covers
// everything.

// A valid codeword, written out from the Hamming(21,16) table instead of
// copying the decoder's loops, so that a layout mistake there can't repeat
// itself here. Positions are 1-indexed; 1, 2, 4, 8, 16 hold parity:
//
//   pos:  3 5 6 7 9 10 11 12 13 14 15 17 18 19 20 21
//   data: 0 1 2 3 4  5  6  7  8  9 10 11 12 13 14 15
//
// Parity bit p covers the data whose position has bit p set. Bit 0 of the
// codeword makes the parity of the whole word even.
module ecc_encode_spec (
    input  wire [15:0] d,
    output wire [21:0] cw
);
    wire p1  = d[0] ^ d[1] ^ d[3] ^ d[4] ^ d[6] ^ d[8] ^ d[10] ^ d[11] ^ d[13] ^ d[15];
    wire p2  = d[0] ^ d[2] ^ d[3] ^ d[5] ^ d[6] ^ d[9] ^ d[10] ^ d[12] ^ d[13];
    wire p4  = d[1] ^ d[2] ^ d[3] ^ d[7] ^ d[8] ^ d[9] ^ d[10] ^ d[14] ^ d[15];
    wire p8  = d[4] ^ d[5] ^ d[6] ^ d[7] ^ d[8] ^ d[9] ^ d[10];
    wire p16 = d[11] ^ d[12] ^ d[13] ^ d[14] ^ d[15];

    wire [21:1] h = {d[15:11], p16, d[10:4], p8, d[3:1], p4, d[0], p2, p1};
    assign cw = {h, ^h};
endmodule

// ── one word ─────────────────────────────────────────────────────────────────
module ecc_word_fv (
    input wire [15:0] data,      // free: what the sender meant
    input wire [21:0] flips      // free: which bits the bus flipped
);
    wire [21:0] sent;
    wire [15:0] out;
    wire        corrected, uncorrectable;

    ecc_encode_spec enc (.d(data), .cw(sent));
    ecc_decode_word dut (.codeword(sent ^ flips), .data_out(out),
                         .corrected(corrected), .uncorrectable(uncorrectable));

    // x & (x-1) clears the lowest set bit, so doing it n times leaves zero
    // exactly when at most n bits were set
    wire [21:0] drop1 = flips & (flips - 1'b1);
    wire [21:0] drop2 = drop1 & (drop1 - 1'b1);
    wire [21:0] drop3 = drop2 & (drop2 - 1'b1);
    wire none  = (flips == 0);
    wire one   = !none && (drop1 == 0);
    wire two   = (drop1 != 0) && (drop2 == 0);
    wire three = (drop2 != 0) && (drop3 == 0);

    always @* begin
        if (none) clean:   assert (out == data && !corrected && !uncorrectable);
        if (one)  fixed:   assert (out == data &&  corrected && !uncorrectable);
        if (two)  flagged: assert (!corrected && uncorrectable);
    end

    // Covers ask the opposite question: show me that this CAN happen. Without
    // them, asserts behind a condition that is never true would pass too.
    always @* begin
        cover (none);
        cover (one);
        cover (two);
        // Beyond what SECDED promises: three flips can look like a single one,
        // get "corrected", and leave wrong data. The Fletcher-32 check behind
        // the decoder is there to catch this.
        cover (three && corrected && out != data);
    end
endmodule

// ── a whole row ──────────────────────────────────────────────────────────────
// ecc_word_fv already proved the Hamming math, so it isn't proved again for 16
// lanes at once (the solver gives up on that). What's left to show is wiring:
// for any bits on the bus at all, a row is 16 separate ecc_decode_words, each
// on its own slice, and the two row flags are the OR of theirs. Together the
// two proofs cover ecc_decode_row.
module ecc_row_fv #(
    parameter ROWS = 16
)(
    input wire [22*ROWS-1:0] row_enc     // free: anything, any number of errors
);
    wire [16*ROWS-1:0] row_out;
    wire               any_corrected, any_uncorrectable;
    wire [ROWS-1:0]    corrected, uncorrectable;

    ecc_decode_row #(.ROWS(ROWS)) dut (
        .row_enc(row_enc), .row_out(row_out),
        .any_corrected(any_corrected), .any_uncorrectable(any_uncorrectable));

    genvar g;
    generate for (g = 0; g < ROWS; g = g + 1) begin : lane
        wire [15:0] out;
        ecc_decode_word proven (.codeword(row_enc[22*g +: 22]), .data_out(out),
                                .corrected(corrected[g]), .uncorrectable(uncorrectable[g]));
        always @* data: assert (row_out[16*g +: 16] == out);
    end endgenerate

    always @* begin
        flag_corrected:     assert (any_corrected == |corrected);
        flag_uncorrectable: assert (any_uncorrectable == |uncorrectable);
        cover (any_corrected && any_uncorrectable);
        cover (!any_corrected && !any_uncorrectable);
    end
endmodule
