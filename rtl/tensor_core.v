// ── tensor core top-level ─────────────────────────────────────────────────────
// Connects: FSM → scratchpad → mac_array16 → output register
// B-strip validation: fletcher32 checks dma_b_row against a companion
// dma_b_checksum every LOAD cycle. A mismatch doesn't stall or abort — it's
// recorded in the scratchpad's valid_flat (see scratchpad.v) and gates the
// MAC array's enable directly (en_gated), while the FSM's own k_cnt/en
// bookkeeping keeps sliding through all K steps untouched. corrupt_count
// (from the FSM) surfaces how many strips were dropped, valid alongside
// result/done — same standing as either, not a footnote.

module tensor_core #(
    parameter ROWS   = 16,
    parameter COLS   = 16,
    parameter K      = 16,
    parameter DATA_W = 16,
    parameter ACC_W  = 32,
    parameter DMA_LAT = 8
)(
    input  wire clk, rst_n,
    input  wire start,
    input  wire [ROWS*DATA_W-1:0] dma_a_row,  // from HBM
    input  wire [COLS*DATA_W-1:0] dma_b_row,
    input  wire [31:0] dma_b_checksum,        // trusted reference, same cycle as dma_b_row
    output wire done,
    output wire load_ready,   // high when a second `start` (next tile) can be accepted
    output wire [$clog2(K+1)-1:0] corrupt_count,  // dropped B-strips in the just-finished tile
    output reg  [ROWS*COLS*ACC_W-1:0] result   // C tile output
);

    // ── B-strip checksum ──────────────────────────────────────────────────────
    wire [31:0] b_checksum_live;
    wire        b_strip_ok = (b_checksum_live == dma_b_checksum);

    fletcher32 #(.WORDS(COLS), .WORD_W(DATA_W)) b_check (
        .row(dma_b_row), .checksum(b_checksum_live)
    );

    // ── FSM signals ───────────────────────────────────────────────────────────
    wire clear, en, drain, we_a, we_b;
    wire [$clog2(K)-1:0] k_step, dma_k;
    wire wr_buf, rd_buf;

    tensor_fsm #(.K(K)) fsm (
        .clk(clk),.rst_n(rst_n),.start(start),.b_strip_ok(b_strip_ok),
        .clear(clear),.en(en),.k_step(k_step),
        .we_a(we_a),.we_b(we_b),.dma_k(dma_k),
        .drain(drain),.done(done),
        .wr_buf(wr_buf),.rd_buf(rd_buf),.load_ready(load_ready),
        .corrupt_count(corrupt_count)
    );

    // ── scratchpad ────────────────────────────────────────────────────────────
    wire [ROWS*DATA_W-1:0] a_flat;
    wire [COLS*DATA_W-1:0] b_flat;
    wire valid_flat;

    scratchpad #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W)) sp (
        .clk(clk),
        .we_a(we_a),.we_b(we_b),.wr_buf(wr_buf),.rd_buf(rd_buf),
        .b_strip_ok(b_strip_ok),
        .dma_k(dma_k),.dma_a_row(dma_a_row),.dma_b_row(dma_b_row),
        .k_step(k_step),.a_flat(a_flat),.b_flat(b_flat),.valid_flat(valid_flat)
    );

    // ── MAC array ─────────────────────────────────────────────────────────────
    wire [ROWS*COLS*ACC_W-1:0] acc_flat;
    wire en_gated = en & valid_flat;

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
