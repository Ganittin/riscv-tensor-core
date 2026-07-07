`timescale 1ns/1ps
// checksum integration test: four tiles run back-to-back (single-buffered,
// waiting for done between each), each with a different corruption pattern.
// B=identity throughout, so dropping any one k-term always zeros exactly one
// column of C (A[i][k]*B[k][j] is only nonzero when j==k) — this lets every
// case share the same "zero out column BAD_K" reference formula.
//
//   tile1: B-strip corrupted at k=5           -> corrupt_count_a=0, corrupt_count_b=1
//   tile2: A-strip corrupted at k=8           -> corrupt_count_a=1, corrupt_count_b=0
//   tile3: BOTH A and B corrupted at k=10     -> corrupt_count_a=1, corrupt_count_b=1,
//          but the k=10 term is still dropped exactly once (not double-dropped,
//          not stalled) — result is identical to a single-fault drop at k=10
//   tile4: fully clean                        -> corrupt_count_a=0, corrupt_count_b=0
//
// All four also prove no stall/retry: every tile takes the same number of
// cycles regardless of corruption, and tile4 proves the per-buffer counters
// reset cleanly after three consecutive corrupted tiles.

module tensor_core_checksum_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16, ACC_W=32;

    reg clk, rst_n, start;
    reg [ROWS*DATA_W-1:0] dma_a_row;
    reg [COLS*DATA_W-1:0] dma_b_row;
    reg [31:0] dma_a_checksum, dma_b_checksum;
    wire done;
    wire [$clog2(K+1)-1:0] corrupt_count_a, corrupt_count_b;
    wire [ROWS*COLS*ACC_W-1:0] result;

    tensor_core #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W),.ACC_W(ACC_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .dma_a_row(dma_a_row), .dma_b_row(dma_b_row),
        .dma_a_checksum(dma_a_checksum), .dma_b_checksum(dma_b_checksum),
        .done(done), .corrupt_count_a(corrupt_count_a), .corrupt_count_b(corrupt_count_b),
        .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer cyc;
    always @(posedge clk) cyc <= cyc + 1;

    integer A [0:15][0:15];
    integer B [0:15][0:15];
    integer C_ref [0:15][0:15];          // full, uncorrupted reference
    integer C_drop5 [0:15][0:15];        // column 5 zeroed  (tile1: B bad at k=5)
    integer C_drop8 [0:15][0:15];        // column 8 zeroed  (tile2: A bad at k=8)
    integer C_drop10 [0:15][0:15];       // column 10 zeroed (tile3: A+B bad at k=10)
    integer i, j, k, errors;
    integer t_start1, t_done1, t_start2, t_done2, t_start3, t_done3, t_start4, t_done4;
    reg [$clog2(K+1)-1:0] ca1, cb1, ca2, cb2, ca3, cb3;

    function [ACC_W-1:0] get_c;
        input integer ii, jj;
        get_c = result[(ii*COLS+jj)*ACC_W +: ACC_W];
    endfunction

    // matches rtl/fletcher32.v exactly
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

    initial begin
        $dumpfile("tensor_core_checksum.vcd");
        $dumpvars(0, tensor_core_checksum_tb);

        errors = 0; cyc = 0;

        // A[i][j]=i+1, B=identity -> C=A (same vectors as tensor_core_tb.v)
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                A[i][j] = i + 1;
                B[i][j] = (i == j) ? 1 : 0;
            end
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                C_ref[i][j] = 0;
                for (k = 0; k < K; k = k+1)
                    C_ref[i][j] = C_ref[i][j] + A[i][k] * B[k][j];
                // B is identity, so A[i][BAD_K]*B[BAD_K][j] is only nonzero
                // when j==BAD_K — dropping any single k just zeros that column
                C_drop5[i][j]  = C_ref[i][j] - A[i][5]  * B[5][j];
                C_drop8[i][j]  = C_ref[i][j] - A[i][8]  * B[8][j];
                C_drop10[i][j] = C_ref[i][j] - A[i][10] * B[10][j];
            end

        rst_n = 0; start = 0; dma_a_row = 0; dma_b_row = 0;
        dma_a_checksum = 0; dma_b_checksum = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        // ── tile1: B-strip corrupted at k=5 ──────────────────────────────────
        t_start1 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;   // settle cycle, same as tensor_core_tb.v

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1) dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = (k == 5) ? (fletcher32_of(dma_b_row) ^ 32'h1) : fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done1 = cyc;
        ca1 = corrupt_count_a; cb1 = corrupt_count_b;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== C_drop5[i][j]) begin
                    $display("FAIL tile1 C[%0d][%0d]=%0d expected=%0d (B bad k=5)",
                             i, j, get_c(i,j), C_drop5[i][j]);
                    errors = errors + 1;
                end
        if (ca1 !== 0) begin $display("FAIL tile1 corrupt_count_a=%0d expected=0", ca1); errors=errors+1; end
        if (cb1 !== 1) begin $display("FAIL tile1 corrupt_count_b=%0d expected=1", cb1); errors=errors+1; end
        @(posedge clk); #1;   // step past the 1-cycle done pulse

        // ── tile2: A-strip corrupted at k=8 ──────────────────────────────────
        t_start2 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1) dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            dma_a_checksum = (k == 8) ? (fletcher32_of(dma_a_row) ^ 32'h1) : fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done2 = cyc;
        ca2 = corrupt_count_a; cb2 = corrupt_count_b;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== C_drop8[i][j]) begin
                    $display("FAIL tile2 C[%0d][%0d]=%0d expected=%0d (A bad k=8)",
                             i, j, get_c(i,j), C_drop8[i][j]);
                    errors = errors + 1;
                end
        if (ca2 !== 1) begin $display("FAIL tile2 corrupt_count_a=%0d expected=1", ca2); errors=errors+1; end
        if (cb2 !== 0) begin $display("FAIL tile2 corrupt_count_b=%0d expected=0", cb2); errors=errors+1; end
        @(posedge clk); #1;

        // ── tile3: BOTH A and B corrupted at the SAME k=10 ───────────────────
        t_start3 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1) dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            dma_a_checksum = (k == 10) ? (fletcher32_of(dma_a_row) ^ 32'h1) : fletcher32_of(dma_a_row);
            dma_b_checksum = (k == 10) ? (fletcher32_of(dma_b_row) ^ 32'h1) : fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done3 = cyc;
        ca3 = corrupt_count_a; cb3 = corrupt_count_b;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== C_drop10[i][j]) begin
                    $display("FAIL tile3 C[%0d][%0d]=%0d expected=%0d (A+B both bad k=10, dropped once)",
                             i, j, get_c(i,j), C_drop10[i][j]);
                    errors = errors + 1;
                end
        if (ca3 !== 1) begin $display("FAIL tile3 corrupt_count_a=%0d expected=1", ca3); errors=errors+1; end
        if (cb3 !== 1) begin $display("FAIL tile3 corrupt_count_b=%0d expected=1", cb3); errors=errors+1; end
        @(posedge clk); #1;

        // ── tile4: fully clean — proves counters reset after 3 corrupted
        //    tiles in a row and corruption doesn't bleed forward ─────────────
        t_start4 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1) dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1) dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done4 = cyc;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== C_ref[i][j]) begin
                    $display("FAIL tile4 C[%0d][%0d]=%0d expected=%0d", i, j, get_c(i,j), C_ref[i][j]);
                    errors = errors + 1;
                end
        if (corrupt_count_a !== 0) begin
            $display("FAIL tile4 corrupt_count_a=%0d expected=0", corrupt_count_a);
            errors = errors + 1;
        end
        if (corrupt_count_b !== 0) begin
            $display("FAIL tile4 corrupt_count_b=%0d expected=0", corrupt_count_b);
            errors = errors + 1;
        end

        $display("────────────────────────────────────────");
        $display("tile1 (B bad k=5)      latency=%0d  corrupt_a=%0d corrupt_b=%0d", t_done1-t_start1, ca1, cb1);
        $display("tile2 (A bad k=8)      latency=%0d  corrupt_a=%0d corrupt_b=%0d", t_done2-t_start2, ca2, cb2);
        $display("tile3 (A+B bad k=10)   latency=%0d  corrupt_a=%0d corrupt_b=%0d", t_done3-t_start3, ca3, cb3);
        $display("tile4 (clean)          latency=%0d  corrupt_a=%0d corrupt_b=%0d", t_done4-t_start4, corrupt_count_a, corrupt_count_b);
        if ((t_done1-t_start1) !== (t_done4-t_start4) ||
            (t_done2-t_start2) !== (t_done4-t_start4) ||
            (t_done3-t_start3) !== (t_done4-t_start4)) begin
            $display("FAIL: a corrupted tile took a different number of cycles — stall/retry detected");
            errors = errors + 1;
        end else
            $display("no stall on any corruption pattern CONFIRMED: all four tiles took identical latency");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
