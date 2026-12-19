// ── fuzz harnesses ───────────────────────────────────────────────────────────
// LANES copies of one unit side by side, on flat packed buses. Crossing between
// Python and the simulator costs about the same for a 32-bit bus as for a
// 8192-bit one, so test_fuzz.py loads a whole numpy array of vectors at once
// instead of one vector at a time. No logic here, only wiring.
`timescale 1ns/1ps

module fuzz_fp16_mul #(parameter LANES = 256)(
    input  wire [16*LANES-1:0] a, b,
    output wire [32*LANES-1:0] y
);
    genvar i;
    generate for (i = 0; i < LANES; i = i + 1) begin : lane
        fp16_mul u (.a(a[16*i +: 16]), .b(b[16*i +: 16]), .result(y[32*i +: 32]));
    end endgenerate
endmodule

module fuzz_fp32_add #(parameter LANES = 256)(
    input  wire [32*LANES-1:0] a, b,
    output wire [32*LANES-1:0] y
);
    genvar i;
    generate for (i = 0; i < LANES; i = i + 1) begin : lane
        fp32_add u (.a(a[32*i +: 32]), .b(b[32*i +: 32]), .result(y[32*i +: 32]));
    end endgenerate
endmodule

// The 93-bit accumulator value travels in a 96-bit slot so lanes stay
// byte-aligned; the top 3 bits of each slot are ignored.
module fuzz_acc_round #(parameter LANES = 256)(
    input  wire [96*LANES-1:0] v,
    output wire [32*LANES-1:0] y
);
    genvar i;
    generate for (i = 0; i < LANES; i = i + 1) begin : lane
        acc_round #(.W(93), .FRAC(48)) u (.acc(v[96*i +: 93]), .result(y[32*i +: 32]));
    end endgenerate
endmodule

module fuzz_mac_cell #(parameter LANES = 16)(
    input  wire                clk, rst_n,
    input  wire [LANES-1:0]    clear, en,
    input  wire [16*LANES-1:0] a, b,
    output wire [32*LANES-1:0] y
);
    genvar i;
    generate for (i = 0; i < LANES; i = i + 1) begin : lane
        mac_cell u (.clk(clk), .rst_n(rst_n), .clear(clear[i]), .en(en[i]),
                    .a(a[16*i +: 16]), .b(b[16*i +: 16]), .acc(y[32*i +: 32]));
    end endgenerate
endmodule
