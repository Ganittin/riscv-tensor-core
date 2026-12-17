// ── tensor core top-level ─────────────────────────────────────────────────────
// Connects: FSM → scratchpad → mac_array16 → output register
// ECC first: dma_a_row_enc/dma_b_row_enc are Hamming-SECDED-encoded (see
// ecc_secded.v) — ecc_decode_row corrects any single-bit flip per element
// before the data ever reaches fletcher32 or the scratchpad, closing the gap
// where both the checker and storage previously shared the exact same
// possibly-corrupted wire. A double-bit (uncorrectable) error falls through
// to the existing checksum path unchanged: fletcher32 checks the (still
// corrupted) decoded row against dma_a_checksum/dma_b_checksum every LOAD
// cycle, and a mismatch on either operand doesn't stall or abort — it's
// recorded in the scratchpad's valid_flat_a/valid_flat_b (see scratchpad.v)
// and gates the MAC array's enable directly (en_gated), while the FSM's own
// k_cnt/en bookkeeping keeps sliding through all K steps untouched.
// a_bad_mask/b_bad_mask (from the FSM) surface exactly which k's were
// dropped per operand; a_corrected_mask/b_corrected_mask surface exactly
// which k's had a single-bit error silently fixed by ECC (not dropped,
// result still correct, but worth watching — a rising correction rate on
// one channel is an early-warning sign, same as ECC-DRAM error counters).
// All four are valid alongside result/done — same standing as either, not a
// footnote. Bitmasks rather than scalar counts specifically because counts
// can't disambiguate "1 k bad on both operands" from "2 different k's each
// bad on one operand" — both give the same counts but a different number of
// terms actually missing. popcount(a_bad_mask | b_bad_mask) is the exact
// number of dropped terms.
//
// Multi-tile: one `start` runs an M×N×K job of m_tiles × n_tiles C tiles,
// each accumulated over k_tiles K-chunks (see fsm.v). The core requests each
// chunk via dma_req + ld_m/ld_n/ld_k; each C tile comes out on its own
// `done` pulse tagged with tile_m/tile_n. With K-chunks, the masks are ORed
// over the tile's chunks and dropped_terms is the exact dropped-term count.
// A 1×1×1 job is exactly the old single-tile behavior.

module tensor_core #(
    parameter ROWS   = 16,
    parameter COLS   = 16,
    parameter K      = 16,
    parameter DATA_W = 16,
    parameter CODE_W = 22,   // DATA_W + Hamming parity + 1 overall-parity bit (see ecc_secded.v)
    parameter ACC_W  = 32,
    parameter DMA_LAT = 8,
    parameter TILE_W = 8,                          // width of tile counts/coords
    parameter DROP_W = TILE_W + $clog2(K) + 1
)(
    input  wire clk, rst_n,
    input  wire start,
    input  wire [TILE_W-1:0] m_tiles, n_tiles, k_tiles,  // job shape in tiles, sampled at start
    input  wire [ROWS*CODE_W-1:0] dma_a_row_enc,  // from HBM, ECC-encoded
    input  wire [COLS*CODE_W-1:0] dma_b_row_enc,
    input  wire [31:0] dma_a_checksum,        // trusted reference, same cycle as dma_a_row_enc
    input  wire [31:0] dma_b_checksum,        // trusted reference, same cycle as dma_b_row_enc
    output wire dma_req,      // 1 cycle: rows k=0..K-1 of chunk (ld_m,ld_n,ld_k) go on the next K cycles
    output wire [TILE_W-1:0] ld_m, ld_n, ld_k,
    output wire done,
    output wire load_ready,   // high when a new job's `start` can be accepted
    output wire [TILE_W-1:0] tile_m, tile_n,  // which C tile `result` holds, valid with done
    output wire [K-1:0] a_bad_mask,        // bit k set: A-strip k was dropped (in any K-chunk) of the just-finished tile
    output wire [K-1:0] b_bad_mask,        // bit k set: B-strip k was dropped (in any K-chunk) of the just-finished tile
    output wire [K-1:0] a_corrected_mask,  // bit k set: A-strip k had a single-bit error ECC fixed
    output wire [K-1:0] b_corrected_mask,  // bit k set: B-strip k had a single-bit error ECC fixed
    output wire [DROP_W-1:0] dropped_terms,  // exact number of k-terms missing from the tile
    output reg  [ROWS*COLS*ACC_W-1:0] result   // C tile output
);

    // ── ECC (SECDED) correction, per element, before anything else sees the data ──
    wire [ROWS*DATA_W-1:0] dma_a_row;
    wire [COLS*DATA_W-1:0] dma_b_row;
    wire a_ecc_corrected, a_ecc_uncorrectable;
    wire b_ecc_corrected, b_ecc_uncorrectable;

    ecc_decode_row #(.ROWS(ROWS), .DATA_W(DATA_W), .CODE_W(CODE_W)) a_ecc (
        .row_enc(dma_a_row_enc), .row_out(dma_a_row),
        .any_corrected(a_ecc_corrected), .any_uncorrectable(a_ecc_uncorrectable)
    );
    ecc_decode_row #(.ROWS(COLS), .DATA_W(DATA_W), .CODE_W(CODE_W)) b_ecc (
        .row_enc(dma_b_row_enc), .row_out(dma_b_row),
        .any_corrected(b_ecc_corrected), .any_uncorrectable(b_ecc_uncorrectable)
    );

    // ── A/B-strip checksums (on ECC-corrected data) ─────────────────────────────
    wire [31:0] a_checksum_live, b_checksum_live;
    wire        a_strip_ok = (a_checksum_live == dma_a_checksum) && !a_ecc_uncorrectable;
    wire        b_strip_ok = (b_checksum_live == dma_b_checksum) && !b_ecc_uncorrectable;

    fletcher32 #(.WORDS(ROWS), .WORD_W(DATA_W)) a_check (
        .row(dma_a_row), .checksum(a_checksum_live)
    );
    fletcher32 #(.WORDS(COLS), .WORD_W(DATA_W)) b_check (
        .row(dma_b_row), .checksum(b_checksum_live)
    );

    // ── FSM signals ───────────────────────────────────────────────────────────
    wire clear, en, drain, we_a, we_b;
    wire [$clog2(K)-1:0] k_step, dma_k;
    wire wr_buf, rd_buf;

    tensor_fsm #(.K(K),.TILE_W(TILE_W),.DROP_W(DROP_W)) fsm (
        .clk(clk),.rst_n(rst_n),.start(start),
        .m_tiles(m_tiles),.n_tiles(n_tiles),.k_tiles(k_tiles),
        .dma_req(dma_req),.ld_m(ld_m),.ld_n(ld_n),.ld_k(ld_k),
        .tile_m(tile_m),.tile_n(tile_n),.dropped_terms(dropped_terms),
        .a_strip_ok(a_strip_ok),.b_strip_ok(b_strip_ok),
        .a_ecc_corrected(a_ecc_corrected),.b_ecc_corrected(b_ecc_corrected),
        .clear(clear),.en(en),.k_step(k_step),
        .we_a(we_a),.we_b(we_b),.dma_k(dma_k),
        .drain(drain),.done(done),
        .wr_buf(wr_buf),.rd_buf(rd_buf),.load_ready(load_ready),
        .a_bad_mask(a_bad_mask),.b_bad_mask(b_bad_mask),
        .a_corrected_mask(a_corrected_mask),.b_corrected_mask(b_corrected_mask)
    );

    // ── scratchpad ────────────────────────────────────────────────────────────
    wire [ROWS*DATA_W-1:0] a_flat;
    wire [COLS*DATA_W-1:0] b_flat;
    wire valid_flat_a, valid_flat_b;

    scratchpad #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W)) sp (
        .clk(clk),
        .we_a(we_a),.we_b(we_b),.wr_buf(wr_buf),.rd_buf(rd_buf),
        .a_strip_ok(a_strip_ok),.b_strip_ok(b_strip_ok),
        .dma_k(dma_k),.dma_a_row(dma_a_row),.dma_b_row(dma_b_row),
        .k_step(k_step),.a_flat(a_flat),.b_flat(b_flat),
        .valid_flat_a(valid_flat_a),.valid_flat_b(valid_flat_b)
    );

    // ── MAC array ─────────────────────────────────────────────────────────────
    wire [ROWS*COLS*ACC_W-1:0] acc_flat;
    wire en_gated = en & valid_flat_a & valid_flat_b;

    mac_array16 #(.ROWS(ROWS),.COLS(COLS),.DATA_W(DATA_W),.ACC_W(ACC_W)) mac (
        .clk(clk),.rst_n(rst_n),
        .clear(clear),.en(en_gated),
        .a_flat(a_flat),.b_flat(b_flat),
        .acc_flat(acc_flat)
    );

    // ── output register (latched on drain) ────────────────────────────────────
    always @(posedge clk)
        if (drain) result <= acc_flat;

endmodule
