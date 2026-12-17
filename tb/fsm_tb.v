`timescale 1ns/1ps
// self-checking FSM testbench — one isolated tile, start → done
//
// checks:
//   * compute state sequence is exactly IDLE→CLEAR→PRIME→COMPUTE→DRAIN→DONE→IDLE
//   * exactly K accumulate (en) pulses, contiguous — no 17th pulse (fence-post)
//   * exactly one clear / drain / done pulse, in order clear < en < drain < done
//   * loader issues exactly K we_a/we_b writes, dma_k = 0..K-1 in order
//   * load_ready drops while loading and returns before done
module fsm_tb;
    parameter K=16, TIMEOUT=200;

    // mirror of tensor_fsm's compute-state encoding
    localparam S_IDLE=3'd0, S_CLEAR=3'd1, S_PRIME=3'd2, S_COMPUTE=3'd3,
               S_DRAIN=3'd4, S_DONE=3'd5;

    reg  clk, rst_n, start, a_strip_ok = 1, b_strip_ok = 1;
    reg  a_ecc_corrected = 0, b_ecc_corrected = 0;
    wire clear, en, drain, done, we_a, we_b;
    wire [$clog2(K)-1:0]      k_step, dma_k;
    wire wr_buf, rd_buf, load_ready;
    wire [K-1:0]              a_bad_mask, b_bad_mask;
    wire [K-1:0]              a_corrected_mask, b_corrected_mask;

    tensor_fsm #(.K(K)) dut (
        .clk(clk),.rst_n(rst_n),.start(start),
        .m_tiles(8'd1),.n_tiles(8'd1),.k_tiles(8'd1),
        .a_strip_ok(a_strip_ok),.b_strip_ok(b_strip_ok),
        .a_ecc_corrected(a_ecc_corrected),.b_ecc_corrected(b_ecc_corrected),
        .clear(clear),.en(en),.k_step(k_step),
        .we_a(we_a),.we_b(we_b),.dma_k(dma_k),
        .drain(drain),.done(done),
        .wr_buf(wr_buf),.rd_buf(rd_buf),.load_ready(load_ready),
        .a_bad_mask(a_bad_mask),.b_bad_mask(b_bad_mask),
        .a_corrected_mask(a_corrected_mask),.b_corrected_mask(b_corrected_mask)
    );

    initial clk=0;
    always #5 clk=~clk;

    // expected compute-state sequence (consecutive duplicates collapsed)
    reg [2:0] exp_seq [0:6];
    reg [2:0] seq     [0:15];
    integer   seq_len;

    integer cycle, errors, i;
    integer n_en, n_clear, n_drain, n_done, n_we_a, n_we_b;
    integer first_en, last_en, clear_cyc, drain_cyc, done_cyc, ready_cyc;
    reg     saw_not_ready;

    initial begin
        $dumpfile("fsm.vcd");
        $dumpvars(0, fsm_tb);
        exp_seq[0]=S_IDLE;    exp_seq[1]=S_CLEAR; exp_seq[2]=S_PRIME;
        exp_seq[3]=S_COMPUTE; exp_seq[4]=S_DRAIN; exp_seq[5]=S_DONE;
        exp_seq[6]=S_IDLE;

        errors=0; cycle=0;
        n_en=0; n_clear=0; n_drain=0; n_done=0; n_we_a=0; n_we_b=0;
        first_en=-1; last_en=-1; clear_cyc=-1; drain_cyc=-1; done_cyc=-1;
        ready_cyc=-1; saw_not_ready=0;

        rst_n=0; start=0;
        repeat(2) @(posedge clk); #1;
        rst_n=1; @(posedge clk); #1;

        if (!load_ready) begin
            $display("FAIL load_ready low after reset");
            errors=errors+1;
        end

        seq[0]=dut.state; seq_len=1;

        start=1; @(posedge clk); #1; start=0;

        $display("cycle | state signals");
        $display("------+-------------------------------------------");

        // run until a couple of cycles past done (or timeout)
        while (cycle < TIMEOUT && !(done_cyc >= 0 && cycle > done_cyc + 2)) begin
            $display(" %4d | st=%0d clear=%b en=%b k=%2d we_a=%b dma_k=%2d drain=%b done=%b load_ready=%b",
                     cycle, dut.state, clear, en, k_step, we_a, dma_k, drain, done, load_ready);

            // state sequence (collapse repeats)
            if (dut.state !== seq[seq_len-1]) begin
                if (seq_len < 16) seq[seq_len]=dut.state;
                seq_len=seq_len+1;
            end

            // loader writes: K of each, dma_k in order
            if (we_a) begin
                if (dma_k !== n_we_a[$clog2(K)-1:0]) begin
                    $display("FAIL we_a #%0d: dma_k=%0d expected %0d", n_we_a, dma_k, n_we_a);
                    errors=errors+1;
                end
                n_we_a=n_we_a+1;
            end
            if (we_b) n_we_b=n_we_b+1;
            if (we_a !== we_b) begin
                $display("FAIL cycle %0d: we_a=%b we_b=%b differ", cycle, we_a, we_b);
                errors=errors+1;
            end

            // compute-side pulses
            if (clear) begin n_clear=n_clear+1; clear_cyc=cycle; end
            if (en) begin
                if (first_en < 0) first_en=cycle;
                else if (last_en != cycle-1) begin
                    $display("FAIL en not contiguous: gap before cycle %0d", cycle);
                    errors=errors+1;
                end
                last_en=cycle;
                n_en=n_en+1;
            end
            if (drain) begin n_drain=n_drain+1; drain_cyc=cycle; end
            if (done)  begin n_done=n_done+1;   done_cyc=cycle;  end

            // load_ready: must drop during LOAD, then come back
            if (!load_ready) saw_not_ready=1;
            else if (saw_not_ready && ready_cyc < 0) ready_cyc=cycle;

            cycle=cycle+1;
            @(posedge clk); #1;
        end

        $display("");

        if (done_cyc < 0) begin
            $display("FAIL timeout: done never asserted within %0d cycles", TIMEOUT);
            errors=errors+1;
        end

        // state sequence
        if (seq_len != 7) begin
            $display("FAIL state sequence length %0d, expected 7", seq_len);
            errors=errors+1;
        end else begin
            for (i=0; i<7; i=i+1)
                if (seq[i] !== exp_seq[i]) begin
                    $display("FAIL state seq[%0d]=%0d expected %0d", i, seq[i], exp_seq[i]);
                    errors=errors+1;
                end
        end

        // pulse counts
        if (n_en != K) begin
            $display("FAIL accumulate pulses: %0d, expected exactly %0d", n_en, K);
            errors=errors+1;
        end
        if (n_we_a != K || n_we_b != K) begin
            $display("FAIL loader writes: we_a=%0d we_b=%0d, expected %0d each", n_we_a, n_we_b, K);
            errors=errors+1;
        end
        if (n_clear != 1 || n_drain != 1 || n_done != 1) begin
            $display("FAIL pulse counts: clear=%0d drain=%0d done=%0d, expected 1 each",
                     n_clear, n_drain, n_done);
            errors=errors+1;
        end

        // ordering: clear < en... < drain < done
        if (!(clear_cyc < first_en && last_en < drain_cyc && drain_cyc < done_cyc)) begin
            $display("FAIL ordering: clear@%0d en@%0d..%0d drain@%0d done@%0d",
                     clear_cyc, first_en, last_en, drain_cyc, done_cyc);
            errors=errors+1;
        end

        // load_ready handshake
        if (!saw_not_ready || ready_cyc < 0 || ready_cyc > done_cyc) begin
            $display("FAIL load_ready: dropped=%b returned@%0d done@%0d",
                     saw_not_ready, ready_cyc, done_cyc);
            errors=errors+1;
        end

        // no bad / corrected strips were injected
        if (a_bad_mask !== 0 || b_bad_mask !== 0 ||
            a_corrected_mask !== 0 || b_corrected_mask !== 0) begin
            $display("FAIL masks nonzero on a clean tile");
            errors=errors+1;
        end

        $display("────────────────────────────────────────────────");
        $display("states: IDLE→CLEAR→PRIME→COMPUTE→DRAIN→DONE→IDLE (%0d transitions seen)", seq_len-1);
        $display("accumulate pulses: %0d (expected %0d), loader writes: %0d", n_en, K, n_we_a);
        $display("start→done latency: %0d cycles", done_cyc+1);
        $display("errors: %0d", errors);
        $display("%s", (errors==0) ? "ALL PASSED" : "FAILURES DETECTED");
        $display("────────────────────────────────────────────────");
        $finish;
    end
endmodule
