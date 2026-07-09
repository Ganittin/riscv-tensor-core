// Extended-Hamming SECDED (Single-Error-Correct, Double-Error-Detect) word
// decoder, plus a per-lane row wrapper. Same class of code real ECC memory
// uses (e.g. 72,64 SECDED on DIMMs) — parity bits interleaved with data bits
// Hamming-style (1-indexed position p is a parity bit iff p is a power of
// two, everything else is data), plus one extra overall-parity bit on top
// for double-error detection.
//
// codeword[CODE_W-1:1] = the Hamming field, 1-indexed positions 1..HFIELD
// codeword[0]          = overall parity bit
//
// For DATA_W=16: 5 Hamming parity bits (2^5=32 >= 16+5+1=22) + 1 overall
// parity bit = 22-bit codeword (HFIELD=21). CODE_W is passed in rather than
// derived from DATA_W inside this module — deriving it would need a
// loop-based "smallest r" function evaluated at elaboration time, which is
// more machinery than this project needs for a single fixed word size; the
// relationship is documented here and at each instantiation site instead.
//
// Decode: recompute the syndrome S from the Hamming parity-group XORs (0 if
// no error is visible within the field, else S is the 1-indexed position of
// the single erroring bit) and the overall parity OP across the whole
// codeword (0 = even total error count, 1 = odd):
//   S==0, OP==0: clean
//   S==0, OP==1: error isolated to the overall-parity bit itself — data
//                unaffected, still counted as corrected
//   S!=0, OP==1: single-bit error in the field at position S — flip and fix
//   S!=0, OP==0: two-bit error — uncorrectable, data_out not to be trusted
//
// No corresponding encoder lives in rtl/: encoding conceptually happens
// off-chip at the true DMA source, the same precedent as dma_a_checksum/
// dma_b_checksum already being tb-supplied "trusted reference" values rather
// than RTL-generated ones (see tensor_core.v). Testbenches build codewords
// with their own ecc_encode_of mirror function, same pattern as
// fletcher32_of mirrors fletcher32.v.

module ecc_decode_word #(
    parameter DATA_W = 16,
    parameter CODE_W = 22
)(
    input  wire [CODE_W-1:0] codeword,
    output reg  [DATA_W-1:0] data_out,
    output reg  corrected,
    output reg  uncorrectable
);
    localparam HFIELD = CODE_W - 1;

    reg [HFIELD:1] hfield, hfield_fixed;
    integer syndrome, pw, j, dpos;
    reg group_xor, overall_bit;

    always @(*) begin
        hfield = codeword[CODE_W-1:1];

        // syndrome: XOR every Hamming parity group (positions sharing bit pw,
        // pw itself included) — a clean group XORs to 0 by construction
        syndrome = 0;
        for (pw = 1; pw <= HFIELD; pw = pw*2) begin
            group_xor = 1'b0;
            for (j = 1; j <= HFIELD; j = j+1)
                if ((j & pw) != 0) group_xor = group_xor ^ hfield[j];
            if (group_xor) syndrome = syndrome + pw;
        end

        overall_bit = (^hfield) ^ codeword[0];

        hfield_fixed  = hfield;
        corrected     = 1'b0;
        uncorrectable = 1'b0;

        if (syndrome == 0 && overall_bit == 1) begin
            corrected = 1'b1;                     // overall-parity bit itself flipped
        end else if (syndrome != 0 && overall_bit == 1) begin
            hfield_fixed[syndrome] = ~hfield[syndrome];
            corrected = 1'b1;
        end else if (syndrome != 0 && overall_bit == 0) begin
            uncorrectable = 1'b1;                 // two-bit error
        end
        // syndrome==0 && overall_bit==0: clean, nothing to do

        // extract data bits from the non-power-of-two (data) positions, in order
        dpos = 0;
        data_out = {DATA_W{1'b0}};
        for (j = 1; j <= HFIELD; j = j+1) begin
            if ((j & (j-1)) != 0) begin
                data_out[dpos] = hfield_fixed[j];
                dpos = dpos + 1;
            end
        end
    end
endmodule

// One ecc_decode_word per element in a strip — matches the per-k drop/track
// granularity used everywhere else in this design (tensor_core.v,
// fsm.v): any_corrected/any_uncorrectable are ORed across all ROWS lanes
// into a single per-strip flag, not exposed per-element.
module ecc_decode_row #(
    parameter ROWS   = 16,
    parameter DATA_W = 16,
    parameter CODE_W = 22
)(
    input  wire [ROWS*CODE_W-1:0] row_enc,
    output wire [ROWS*DATA_W-1:0] row_out,
    output wire any_corrected,
    output wire any_uncorrectable
);
    wire [ROWS-1:0] lane_corrected, lane_uncorrectable;

    genvar g;
    generate
        for (g = 0; g < ROWS; g = g+1) begin : LANE
            ecc_decode_word #(.DATA_W(DATA_W), .CODE_W(CODE_W)) u (
                .codeword     (row_enc[g*CODE_W +: CODE_W]),
                .data_out     (row_out[g*DATA_W +: DATA_W]),
                .corrected    (lane_corrected[g]),
                .uncorrectable(lane_uncorrectable[g])
            );
        end
    endgenerate

    assign any_corrected     = |lane_corrected;
    assign any_uncorrectable = |lane_uncorrectable;
endmodule
