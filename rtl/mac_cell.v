// ── MAC cell ─────────────────────────────────────────────────────────────────
// fp16 × fp16 products, accumulated EXACTLY in wide fixed point, rounded to
// fp32 once on the way out. acc = round_fp32(Σ a·b).
//
// Why not acc <= fp32_add(acc, a*b)? That puts a full IEEE add (align,
// add, normalize, round — ~50 ns on ECP5) inside a one-cycle feedback loop,
// and a loop can't be pipelined: a P-stage adder can only accept a new add
// every P cycles, because each add needs the previous one's result. So the
// loop has to get cheap instead.
//
// It can, because fp16 is tiny: every finite fp16×fp16 product is an exact
// integer multiple of 2^-48 (smallest subnormal squared) and below 2^32, so
// it fits exactly in an 80-bit fixed-point number (32 integer + 48 fraction
// bits). Summing those is plain integer addition — no alignment between
// terms, no normalization, no rounding, and no error at all.
//
// The sum is kept in CARRY-SAVE form: two registers, acc_s and acc_c, whose
// sum is the total. A normal add has to finish its carries, and here a carry
// can ripple through all 93 bits before the next add may start. Carry-save
// doesn't finish them. Each bit adds its own three inputs (sum, carry, new
// addend) and writes down a sum bit and a carry bit for its neighbor to use
// NEXT cycle, so the loop is one full adder deep at any width. The one real
// 93-bit add, acc_s + acc_c, moves out of the loop, onto the way out, where
// a later step can pipeline it.
//
//   fp16_mul (exact) → align into the 80-bit frame → 3:2 → {acc_s, acc_c} ─┐
//                                                     ↑────────────────────┤
//                          acc (fp32, RNE) ← acc_round ← acc_s + acc_c ←───┘
//
// The split between the two isn't unique (5 is 5+0 or 1+4), so acc_s and
// acc_c mean nothing alone; only their sum mod 2^WIDE does. formal/mac_cell.sby
// proves that the sum, and acc, always match the single-register version.
//
// Width: 80 frame bits + GUARD headroom bits + sign. GUARD=12 holds 4096
// terms without overflow — exactly the most a tile can accumulate
// (k_tiles ≤ 255 with TILE_W=8, × K=16 = 4080). Results are the exact sum
// rounded once, so they're order-independent (same answer however K is
// chunked) and at least as accurate as sequential fp32 accumulation —
// strictly more when the old per-step rounding would have lost bits.
//
// Inf/NaN can't live in a fixed-point number, so they're tracked beside it
// in spec_val, updated with the exact priority rules fp32_add.v applied per
// step (acc NaN > product NaN > inf + -inf = invalid > inf), so special-value
// behavior is unchanged from the sequential-fp32 cell. A finite result can
// never overflow to inf or come out subnormal in fp32 (see acc_round.v).
// Zero is always +0, as before (fp32_add's exact cancellation gave +0, and
// the accumulator starts at +0).

module mac_cell #(
    parameter DATA_W = 16,
    parameter ACC_W  = 32,
    parameter GUARD  = 12
)(
    input  wire                clk,
    input  wire                rst_n,   // active-low async reset
    input  wire                clear,   // sync: zero the accumulator (tile boundary)
    input  wire                en,      // enable: accumulate this cycle
    input  wire [DATA_W-1:0]   a,       // operand A (scalar broadcast row), fp16
    input  wire [DATA_W-1:0]   b,       // operand B (from scratchpad col), fp16
    output wire [ACC_W-1:0]    acc      // exact running sum, rounded to fp32
);
    localparam FRAC  = 48;                 // LSB = 2^-48
    localparam FRAME = 80;                 // every finite product fits here
    localparam WIDE  = FRAME + GUARD + 1;  // + headroom + sign
    localparam [31:0] DEFAULT_QNAN = 32'h7FC0_0000;

    // ── exact product, as fp32 ────────────────────────────────────────────────
    wire [31:0] product;
    fp16_mul u_mul (.a(a), .b(b), .result(product));

    wire        p_sign = product[31];
    wire [7:0]  p_exp  = product[30:23];
    wire [22:0] p_frac = product[22:0];
    wire        p_spec = (p_exp == 8'hFF);
    wire        p_nan  = p_spec && (p_frac != 0);
    wire        p_inf  = p_spec && (p_frac == 0);
    wire        p_zero = (p_exp == 8'd0);   // products are never fp32-subnormal

    // ── align into the fixed-point frame ──────────────────────────────────────
    // value = {1,frac} × 2^(exp-150) = {1,frac} × 2^(exp-102) LSBs, and a
    // finite nonzero product has exp in [79,158] (2^-48 .. <2^32), so shift
    // left by exp-79 then drop 23 bits. Those dropped bits are always zero:
    // the product only has 22 significant bits and is a multiple of 2^-48.
    wire [7:0]          t       = p_exp - 8'd79;
    wire [FRAME+23:0]   shifted = {{FRAME{1'b0}}, 1'b1, p_frac} << t;
    wire [FRAME-1:0]    p_mag   = (p_spec || p_zero) ? {FRAME{1'b0}} : shifted[FRAME+22:23];
    // Negative products: -x = ~x + 1. Only the ~x is done here; the +1 is
    // p_sign, which drops into the carry word's empty bit 0 below. (-0 works
    // out too: ~0 + 1 = 0 mod 2^WIDE.)
    wire [WIDE-1:0] addend = {{(WIDE-FRAME){1'b0}}, p_mag} ^ {WIDE{p_sign}};

    // ── 3:2 compressor: one full adder per bit, no carry chain ────────────────
    //   acc_s + acc_c + addend + p_sign  ==  next_s + next_c   (mod 2^WIDE)
    // A carry out of bit i is worth 2^(i+1), hence the shift left by one. The
    // carry out of the top bit is dropped, as in any two's-complement add.
    reg  [WIDE-1:0] acc_s, acc_c;
    wire [WIDE-1:0] next_s = acc_s ^ acc_c ^ addend;
    wire [WIDE-1:0] maj    = (acc_s & acc_c) | (acc_s & addend) | (acc_c & addend);
    wire [WIDE-1:0] next_c = {maj[WIDE-2:0], p_sign};

    // ── accumulator + inf/NaN side state ──────────────────────────────────────
    reg                   spec;       // acc is inf or NaN; value in spec_val
    reg        [31:0]     spec_val;
    wire acc_nan = spec && (spec_val[22:0] != 0);
    wire acc_inf = spec && (spec_val[22:0] == 0);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_s <= 0; acc_c <= 0; spec <= 1'b0; spec_val <= 32'd0;
        end else if (clear) begin
            acc_s <= 0; acc_c <= 0; spec <= 1'b0; spec_val <= 32'd0;   // +0.0
        end else if (en) begin
            acc_s <= next_s;
            acc_c <= next_c;
            // same priority fp32_add.v applied to (acc, product) every step
            if (acc_nan)
                ;                                            // NaN sticks
            else if (p_nan) begin
                spec <= 1'b1; spec_val <= product | 32'h0040_0000;   // quiet
            end else if (acc_inf && p_inf) begin
                if (spec_val[31] != p_sign) spec_val <= DEFAULT_QNAN; // inf + -inf
            end else if (p_inf) begin
                spec <= 1'b1; spec_val <= product;
            end
        end
    end

    // ── finish the carries, then the single rounding step ─────────────────────
    wire signed [WIDE-1:0] acc_w = acc_s + acc_c;
    wire [31:0] rounded;
    acc_round #(.W(WIDE), .FRAC(FRAC)) u_round (.acc(acc_w), .result(rounded));

    assign acc = spec ? spec_val : rounded;

`ifdef FORMAL
    // formal proof only, never simulated or synthesized: see formal/mac_cell_props.vh
    `include "mac_cell_props.vh"
`endif

endmodule
