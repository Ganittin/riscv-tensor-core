`timescale 1ns/1ps
// checksum integration test: tile 1 has one B-strip (k=5) deliberately
// corrupted (its dma_b_checksum doesn't match the live Fletcher-32 of the
// row it's paired with). Proves:
//   1) result excludes exactly that one k-term from the sum (not a full
//      16-term GEMM) — since B=identity, dropping k=5 means column 5 of
//      C loses its only nonzero contributor and comes out 0 instead of i+1
//   2) corrupt_count==1 at done
//   3) the load takes the same number of cycles as a clean load — no
//      stall/retry on the bad strip, it's just dropped and slid past
//   4) a second, fully clean tile right after reports corrupt_count==0 and
//      the full correct result — the per-buffer counter resets properly and
//      corruption in one tile doesn't bleed into the next

module tensor_core_checksum_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16, ACC_W=32;

    reg clk, rst_n, start;
    reg [ROWS*DATA_W-1:0] dma_a_row;
    reg [COLS*DATA_W-1:0] dma_b_row;
    reg [31:0] dma_b_checksum;
    wire done;
    wire [$clog2(K+1)-1:0] corrupt_count;
    wire [ROWS*COLS*ACC_W-1:0] result;

    tensor_core #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W),.ACC_W(ACC_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .dma_a_row(dma_a_row), .dma_b_row(dma_b_row), .dma_b_checksum(dma_b_checksum),
        .done(done), .corrupt_count(corrupt_count), .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer cyc;
    always @(posedge clk) cyc <= cyc + 1;

    integer A [0:15][0:15];
    integer B [0:15][0:15];
    integer C_ref [0:15][0:15];         // full, uncorrupted reference
    integer C_ref_dropped [0:15][0:15]; // reference with k=5's term excluded
    integer i, j, k, errors;
    integer t_start1, t_done1, t_start2, t_done2;
    integer BAD_K;
    reg [$clog2(K+1)-1:0] corrupt_count1_captured;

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

        errors = 0; BAD_K = 5; cyc = 0;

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
                // dropping k=BAD_K only removes a nonzero term from column
                // BAD_K itself, since B is identity (A[i][BAD_K]*B[BAD_K][j]
                // is only nonzero when j==BAD_K)
                C_ref_dropped[i][j] = C_ref[i][j] - A[i][BAD_K] * B[BAD_K][j];
            end

        rst_n = 0; start = 0; dma_a_row = 0; dma_b_row = 0; dma_b_checksum = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        // ── tile 1: stream K rows, corrupt the checksum on k=BAD_K only ─────
        t_start1 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;   // settle cycle, same as tensor_core_tb.v

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1)
                dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1)
                dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            if (k == BAD_K)
                dma_b_checksum = fletcher32_of(dma_b_row) ^ 32'h0000_0001; // wrong on purpose
            else
                dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done1 = cyc;

        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== C_ref_dropped[i][j]) begin
                    $display("FAIL tile1 C[%0d][%0d]=%0d expected=%0d (k=%0d dropped)",
                             i, j, get_c(i,j), C_ref_dropped[i][j], BAD_K);
                    errors = errors + 1;
                end
        corrupt_count1_captured = corrupt_count;
        if (corrupt_count1_captured !== 1) begin
            $display("FAIL tile1 corrupt_count=%0d expected=1", corrupt_count1_captured);
            errors = errors + 1;
        end

        @(posedge clk); #1;   // step past the 1-cycle done pulse

        // ── tile 2: fully clean, right after — proves the counter resets
        //    and corruption doesn't bleed into the next tile ─────────────────
        t_start2 = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1)
                dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1)
                dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        wait (done); #1;
        t_done2 = cyc;

        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                if (get_c(i,j) !== C_ref[i][j]) begin
                    $display("FAIL tile2 C[%0d][%0d]=%0d expected=%0d",
                             i, j, get_c(i,j), C_ref[i][j]);
                    errors = errors + 1;
                end
        if (corrupt_count !== 0) begin
            $display("FAIL tile2 corrupt_count=%0d expected=0", corrupt_count);
            errors = errors + 1;
        end

        $display("────────────────────────────────────────");
        $display("tile1 (1 corrupted strip) latency: %0d cycles, corrupt_count=%0d",
                  t_done1 - t_start1, corrupt_count1_captured);
        $display("tile2 (clean) latency:              %0d cycles", t_done2 - t_start2);
        if ((t_done1 - t_start1) !== (t_done2 - t_start2)) begin
            $display("FAIL: corrupted tile took a different number of cycles — stall/retry detected");
            errors = errors + 1;
        end else
            $display("no stall on corruption CONFIRMED: identical latency to a clean tile");
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
