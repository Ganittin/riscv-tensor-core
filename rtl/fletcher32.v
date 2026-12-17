// Fletcher-32 over a row of WORDS x WORD_W-bit words — combinational.
// Same running-sums-mod-65535 algorithm as sw/matmul_checked.c's
// fletcher32_row(): s0=(s0+word)%65535; s1=(s1+s0)%65535; checksum={s1,s0}.
// The software version reinterprets a float row as pairs of uint16; our rows
// are already WORD_W-bit integers per element, so each element maps to one
// Fletcher-32 word directly — no reinterpret step needed.
//
// No `%` in hardware: a combinational modulo is a divider, and the original
// loop unrolled into 2*WORDS chained 32-bit dividers per instance. Instead,
// since 2^16 = 65536 ≡ 1 (mod 65535), a 16-bit add's carry-out is worth
// exactly 1 — so "add, then add the carry back in at the bottom" (end-around
// carry, i.e. ones'-complement addition) is already addition mod 65535.
// One catch: ones'-complement has two zeros, 0x0000 and 0xFFFF, and `%`
// never returns 0xFFFF. Intermediate sums are left in that redundant form
// (still correct mod 65535) and 0xFFFF is folded to 0 once, at the output,
// so the checksum stays bit-identical to the software reference.
//
// Tree, not chain: the software loop is a running sum — 2*WORDS adds, each
// waiting on the previous one — and swapping `%` for end-around carry alone
// barely shortens that chain (118 -> 111 LUT6 levels). So the sums are
// reshaped to have no running dependency at all:
//   s0 = Σ w_i                    — a plain adder tree, log2(WORDS) deep
//   s1 = Σ s0_k (k = 0..WORDS-1) = Σ (WORDS - i) * w_i
//        (word i is counted once by every running s0 from step i onward)
// The weights are constants, and multiplying by 2^b mod 65535 is just a
// 16-bit rotate-left by b (2^16 ≡ 1 again), so each (WORDS - i) * w_i is
// a handful of rotated copies of w_i — e.g. 13*w = rotl(w,3)+rotl(w,2)+w —
// and s1 is one adder tree over all of them. Same result mod 65535, by
// construction, so the final 0xFFFF fold still makes it bit-identical.
// WORD_W must be <= 16 (it's Fletcher-32: 16-bit words).

module fletcher32 #(
    parameter WORDS  = 16,
    parameter WORD_W = 16
)(
    input  wire [WORDS*WORD_W-1:0] row,
    output wire [31:0] checksum
);
    // x + y mod 65535, for x, y in 0..0xFFFF. The second add can't carry:
    // if the first one carried, its low 16 bits are at most 0xFFFE.
    function [15:0] oc_add;
        input [15:0] x, y;
        reg   [16:0] s;
        begin
            s      = x + y;
            oc_add = s[15:0] + s[16];
        end
    endfunction

    // x * 2^b mod 65535 (b < 16)
    function [15:0] rotl;
        input [15:0] x;
        input integer b;
        rotl = (x << b) | (x >> (16 - b));
    endfunction

    // in-place pairwise reduction of t[0..N-1] (N a power of two) into t[0];
    // zero slots are the identity and constant-fold away in synthesis
    localparam WB = $clog2(WORDS + 1);           // bits in the largest weight
    localparam N0 = 1 << $clog2(WORDS);          // s0 tree width
    localparam N1 = 1 << $clog2(WORDS * WB);     // s1 tree width (slot per i,b)

    reg [15:0] t0 [0:N0-1];
    reg [15:0] t1 [0:N1-1];
    reg [15:0] s0, s1;
    integer i, b, j, w;

    always @(*) begin
        for (j = 0; j < N0; j = j + 1) t0[j] = 16'd0;
        for (j = 0; j < N1; j = j + 1) t1[j] = 16'd0;
        for (i = 0; i < WORDS; i = i + 1) begin
            t0[i] = row[i*WORD_W +: WORD_W];
            for (b = 0; b < WB; b = b + 1)
                if (((WORDS - i) >> b) & 1)
                    t1[i*WB + b] = rotl(row[i*WORD_W +: WORD_W], b);
        end
        for (w = N0; w > 1; w = w / 2)
            for (j = 0; j < w / 2; j = j + 1)
                t0[j] = oc_add(t0[2*j], t0[2*j+1]);
        for (w = N1; w > 1; w = w / 2)
            for (j = 0; j < w / 2; j = j + 1)
                t1[j] = oc_add(t1[2*j], t1[2*j+1]);
        s0 = t0[0];
        s1 = t1[0];
    end

    // canonicalize ones'-complement "negative zero"
    wire [15:0] s0_c = (s0 == 16'hFFFF) ? 16'd0 : s0;
    wire [15:0] s1_c = (s1 == 16'hFFFF) ? 16'd0 : s1;

    assign checksum = {s1_c, s0_c};
endmodule
