`timescale 1ns/1ps
`include "fp_test_utils.vh"
// integration test: drives tensor_core.v end-to-end through the real DMA
// interface (FSM -> scratchpad -> mac_array16 -> output register), unlike
// mac_array16_tb.v which drives a_flat/b_flat directly and never exercises
// the scratchpad's registered-read latency the PRIME state was built to fix.
//
// A/B values are still plain integers (easy to eyeball) but are fp16-encoded
// before hitting the DMA bus -- fletcher32_of/ecc_encode_of operate on raw
// bits and don't care whether those bits are int or fp16, so only the
// packing (real_to_fp16) and the expected-result comparison (real_to_fp32)
// need to change.

module tensor_core_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16, CODE_W=22, HFIELD=21, ACC_W=32;

    reg clk, rst_n, start;
    reg [ROWS*DATA_W-1:0] dma_a_row;       // plain, used only to compute dma_a_checksum
    reg [COLS*DATA_W-1:0] dma_b_row;
    reg [ROWS*CODE_W-1:0] dma_a_row_enc;   // ECC-encoded, drives the dut
    reg [COLS*CODE_W-1:0] dma_b_row_enc;
    reg [31:0] dma_a_checksum, dma_b_checksum;
    wire done;
    wire [K-1:0] a_bad_mask, b_bad_mask;
    wire [K-1:0] a_corrected_mask, b_corrected_mask;
    wire [ROWS*COLS*ACC_W-1:0] result;

    tensor_core #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W),.CODE_W(CODE_W),.ACC_W(ACC_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .m_tiles(8'd1), .n_tiles(8'd1), .k_tiles(8'd1),
        .dma_a_row_enc(dma_a_row_enc), .dma_b_row_enc(dma_b_row_enc),
        .dma_a_checksum(dma_a_checksum), .dma_b_checksum(dma_b_checksum),
        .done(done), .a_bad_mask(a_bad_mask), .b_bad_mask(b_bad_mask),
        .a_corrected_mask(a_corrected_mask), .b_corrected_mask(b_corrected_mask),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer A [0:15][0:15];
    integer B [0:15][0:15];
    real    C_ref [0:15][0:15];
    integer i, j, k, errors;

    function [ACC_W-1:0] get_c;
        input integer ii, jj;
        get_c = result[(ii*COLS+jj)*ACC_W +: ACC_W];
    endfunction

    // matches rtl/fletcher32.v exactly — used to supply a correct
    // dma_b_checksum for every clean B-strip in this regression test
    function [31:0] fletcher32_of;
        input [COLS*DATA_W-1:0] row_in;
        integer m;
        reg [31:0] s0f, s1f;
        begin
            s0f = 0; s1f = 0;
            for (m = 0; m < COLS; m = m+1) begin
                s0f = (s0f + row_in[m*DATA_W +: DATA_W]) % 65535;
                s1f = (s1f + s0f) % 65535;
            end
            fletcher32_of = {s1f[15:0], s0f[15:0]};
        end
    endfunction

    // matches rtl/ecc_secded.v's per-element encode layout exactly — used to
    // build the ECC-encoded bus for every clean element in this regression test
    function [CODE_W-1:0] ecc_encode_of;
        input [DATA_W-1:0] data_in;
        integer p, pw, dpos;
        reg [HFIELD:1] hfield;
        reg group_xor;
        begin
            dpos = 0;
            for (p = 1; p <= HFIELD; p = p+1) begin
                if ((p & (p-1)) != 0) begin
                    hfield[p] = data_in[dpos];
                    dpos = dpos + 1;
                end else
                    hfield[p] = 1'b0;
            end
            for (pw = 1; pw <= HFIELD; pw = pw*2) begin
                group_xor = 1'b0;
                for (p = 1; p <= HFIELD; p = p+1)
                    if ((p & pw) != 0 && p != pw) group_xor = group_xor ^ hfield[p];
                hfield[pw] = group_xor;
            end
            ecc_encode_of = {hfield, ^hfield};
        end
    endfunction

    initial begin
        $dumpfile("tensor_core.vcd");
        $dumpvars(0, tensor_core_tb);

        errors = 0;

        // A[i][j] = i+1, B = identity -> C = A  (same vectors as mac_array16_tb.v)
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                A[i][j] = i + 1;
                B[i][j] = (i == j) ? 1 : 0;
            end

        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                C_ref[i][j] = 0.0;
                for (k = 0; k < K; k = k+1)
                    C_ref[i][j] = C_ref[i][j] + A[i][k] * B[k][j];
            end

        rst_n = 0; start = 0; dma_a_row_enc = 0; dma_b_row_enc = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        start = 1; @(posedge clk); #1; start = 0;

        // LOAD's first window (dma_cnt=0, we_a still 0) is a settle cycle —
        // burn it before the row loop so row k lands in the window the
        // scratchpad actually samples for bank[k].
        @(posedge clk); #1;

        // one K-column of A (all ROWS values) + one K-row of B (all COLS
        // values) presented per cycle, K cycles total
        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) begin
                dma_a_row[i*DATA_W +: DATA_W] = real_to_fp16(A[i][k]);
                dma_a_row_enc[i*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(A[i][k]));
            end
            for (j = 0; j < COLS; j = j+1) begin
                dma_b_row[j*DATA_W +: DATA_W] = real_to_fp16(B[k][j]);
                dma_b_row_enc[j*CODE_W +: CODE_W] = ecc_encode_of(real_to_fp16(B[k][j]));
            end
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;

        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== real_to_fp32(C_ref[i][j])) begin
                    $display("FAIL C[%0d][%0d]=%g expected=%g",
                             i, j, fp32_to_real(get_c(i,j)), C_ref[i][j]);
                    errors = errors + 1;
                end

        if (a_bad_mask !== 0) begin
            $display("FAIL a_bad_mask=%b expected=0 (all A-strips were clean)", a_bad_mask);
            errors = errors + 1;
        end
        if (b_bad_mask !== 0) begin
            $display("FAIL b_bad_mask=%b expected=0 (all B-strips were clean)", b_bad_mask);
            errors = errors + 1;
        end
        if (a_corrected_mask !== 0) begin
            $display("FAIL a_corrected_mask=%b expected=0 (no ECC corrections)", a_corrected_mask);
            errors = errors + 1;
        end
        if (b_corrected_mask !== 0) begin
            $display("FAIL b_corrected_mask=%b expected=0 (no ECC corrections)", b_corrected_mask);
            errors = errors + 1;
        end

        $display("────────────────────────────────────────");
        $display("tensor_core integration: FSM + scratchpad + mac_array16 + drain");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
