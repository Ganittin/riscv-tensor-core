// Fletcher-32 over a row of WORDS x WORD_W-bit words — combinational.
// Same running-sums-mod-65535 algorithm as sw/matmul_checked.c's
// fletcher32_row(): s0=(s0+word)%65535; s1=(s1+s0)%65535; checksum={s1,s0}.
// The software version reinterprets a float row as pairs of uint16; our rows
// are already WORD_W-bit integers per element, so each element maps to one
// Fletcher-32 word directly — no reinterpret step needed.

module fletcher32 #(
    parameter WORDS  = 16,
    parameter WORD_W = 16
)(
    input  wire [WORDS*WORD_W-1:0] row,
    output wire [31:0] checksum
);
    reg [31:0] s0, s1;
    integer i;

    always @(*) begin
        s0 = 32'd0;
        s1 = 32'd0;
        for (i = 0; i < WORDS; i = i + 1) begin
            s0 = (s0 + row[i*WORD_W +: WORD_W]) % 32'd65535;
            s1 = (s1 + s0) % 32'd65535;
        end
    end

    assign checksum = {s1[15:0], s0[15:0]};
endmodule
