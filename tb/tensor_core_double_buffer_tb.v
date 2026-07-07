`timescale 1ns/1ps
// double-buffering integration test: two distinct tiles driven back-to-back
// through the same start/dma_a_row/dma_b_row interface. Proves:
//   1) both tiles' results are correct
//   2) tile B's LOAD genuinely overlapped tile A's compute (measured, not
//      assumed) — done-to-done delta must beat the single-tile latency
//   3) a premature third `start` (while load_ready=0) is ignored and does
//      not corrupt tile B's data

module tensor_core_double_buffer_tb;
    parameter ROWS=16, COLS=16, K=16, DATA_W=16, ACC_W=32;

    reg clk, rst_n, start;
    reg [ROWS*DATA_W-1:0] dma_a_row;
    reg [COLS*DATA_W-1:0] dma_b_row;
    reg [31:0] dma_a_checksum, dma_b_checksum;
    wire done, load_ready;
    wire [$clog2(K+1)-1:0] corrupt_count_a, corrupt_count_b;
    wire [ROWS*COLS*ACC_W-1:0] result;

    tensor_core #(.ROWS(ROWS),.COLS(COLS),.K(K),.DATA_W(DATA_W),.ACC_W(ACC_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .dma_a_row(dma_a_row), .dma_b_row(dma_b_row),
        .dma_a_checksum(dma_a_checksum), .dma_b_checksum(dma_b_checksum),
        .done(done), .load_ready(load_ready),
        .corrupt_count_a(corrupt_count_a), .corrupt_count_b(corrupt_count_b), .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer cyc;
    always @(posedge clk) cyc <= cyc + 1;

    integer A [0:15][0:15];
    integer B [0:15][0:15];
    integer C_ref [0:15][0:15];
    integer A2 [0:15][0:15];
    integer B2 [0:15][0:15];
    integer C2_ref [0:15][0:15];
    integer i, j, k, errors;
    integer t_startA, t_doneA, t_doneB;
    reg [ACC_W-1:0] resultA_captured [0:15][0:15];
    reg [$clog2(K+1)-1:0] corrupt_countA_a_captured, corrupt_countA_b_captured;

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

    initial begin
        $dumpfile("tensor_core_double_buffer.vcd");
        $dumpvars(0, tensor_core_double_buffer_tb);

        errors = 0; cyc = 0;

        // tile A: A[i][j]=i+1, B=identity -> C=A
        // tile B: A2[i][j]=(i+1)*2, B2=identity -> C2=A2 (distinguishable from A)
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                A[i][j]  = i + 1;
                B[i][j]  = (i == j) ? 1 : 0;
                A2[i][j] = (i + 1) * 2;
                B2[i][j] = (i == j) ? 1 : 0;
            end
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                C_ref[i][j] = 0;
                C2_ref[i][j] = 0;
                for (k = 0; k < K; k = k+1) begin
                    C_ref[i][j]  = C_ref[i][j]  + A[i][k]  * B[k][j];
                    C2_ref[i][j] = C2_ref[i][j] + A2[i][k] * B2[k][j];
                end
            end

        rst_n = 0; start = 0; dma_a_row = 0; dma_b_row = 0;
        repeat(2) @(posedge clk); #1;
        rst_n = 1; @(posedge clk); #1;

        // ── tile A: start + stream K rows ───────────────────────────────────
        t_startA = cyc;
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;   // settle cycle (loader's first window, we_a still 0)

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1)
                dma_a_row[i*DATA_W +: DATA_W] = A[i][k];
            for (j = 0; j < COLS; j = j+1)
                dma_b_row[j*DATA_W +: DATA_W] = B[k][j];
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        // ── tile B: as soon as the loader is free again, pulse start and
        //    stream tile B's rows — this overlaps tile A's CLEAR/PRIME/
        //    COMPUTE/DRAIN with tile B's LOAD, which is the entire point.
        wait (load_ready);
        start = 1; @(posedge clk); #1; start = 0;
        @(posedge clk); #1;   // settle cycle, same as tile A

        for (k = 0; k < K; k = k+1) begin
            for (i = 0; i < ROWS; i = i+1)
                dma_a_row[i*DATA_W +: DATA_W] = A2[i][k];
            for (j = 0; j < COLS; j = j+1)
                dma_b_row[j*DATA_W +: DATA_W] = B2[k][j];
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1;
        end

        // ── negative case: pulse a bogus third start while load_ready=0
        //    (loader already free again after tile B's load, but tile B's
        //    compute hasn't even started/finished yet) — the occupancy guard
        //    (shadow_valid) must still be set from tile B, so this must be
        //    dropped, not silently accepted as a corrupting third tile.
        if (!load_ready) begin
            $display("negative case: load_ready=0, pulsing bogus 3rd start (should be ignored)");
            start = 1;
            for (i = 0; i < ROWS; i = i+1) dma_a_row[i*DATA_W +: DATA_W] = 16'hDEAD;
            for (j = 0; j < COLS; j = j+1) dma_b_row[j*DATA_W +: DATA_W] = 16'hBEEF;
            dma_a_checksum = fletcher32_of(dma_a_row);
            dma_b_checksum = fletcher32_of(dma_b_row);
            @(posedge clk); #1; start = 0;
        end else begin
            $display("negative case SKIPPED: load_ready was already 1 (timing assumption wrong)");
            errors = errors + 1;
        end

        // ── capture tile A's done/result ────────────────────────────────────
        wait (done); #1;
        t_doneA = cyc;
        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1)
                resultA_captured[i][j] = get_c(i,j);
        corrupt_countA_a_captured = corrupt_count_a;
        corrupt_countA_b_captured = corrupt_count_b;
        @(posedge clk); #1;   // step past the 1-cycle done pulse

        // ── capture tile B's done/result ────────────────────────────────────
        wait (done); #1;
        t_doneB = cyc;

        for (i = 0; i < 16; i = i+1)
            for (j = 0; j < 16; j = j+1) begin
                if (resultA_captured[i][j] !== C_ref[i][j]) begin
                    $display("FAIL tile A C[%0d][%0d]=%0d expected=%0d",
                             i, j, resultA_captured[i][j], C_ref[i][j]);
                    errors = errors + 1;
                end
                if (get_c(i,j) !== C2_ref[i][j]) begin
                    $display("FAIL tile B C[%0d][%0d]=%0d expected=%0d",
                             i, j, get_c(i,j), C2_ref[i][j]);
                    errors = errors + 1;
                end
            end

        if (corrupt_countA_a_captured !== 0) begin
            $display("FAIL tile A corrupt_count_a=%0d expected=0", corrupt_countA_a_captured);
            errors = errors + 1;
        end
        if (corrupt_countA_b_captured !== 0) begin
            $display("FAIL tile A corrupt_count_b=%0d expected=0", corrupt_countA_b_captured);
            errors = errors + 1;
        end
        if (corrupt_count_a !== 0) begin
            $display("FAIL tile B corrupt_count_a=%0d expected=0", corrupt_count_a);
            errors = errors + 1;
        end
        if (corrupt_count_b !== 0) begin
            $display("FAIL tile B corrupt_count_b=%0d expected=0", corrupt_count_b);
            errors = errors + 1;
        end

        $display("────────────────────────────────────────");
        $display("tile A latency (start->done):  %0d cycles", t_doneA - t_startA);
        $display("tile B delta   (doneA->doneB):  %0d cycles", t_doneB - t_doneA);
        if (t_doneB - t_doneA < t_doneA - t_startA)
            $display("double buffering CONFIRMED: tile B overlapped tile A's compute");
        else begin
            $display("double buffering FAILED: no overlap measured");
            errors = errors + 1;
        end
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────");
        $finish;
    end
endmodule
