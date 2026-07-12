// ── shared FP16/FP32 test helpers ────────────────────────────────────────────
// `included (not compiled standalone) by testbenches that need to build fp16
// inputs or check fp32 outputs against an independent reference. Deliberately
// implemented a different way than the RTL (rebiasing a native Verilog `real`
// double's bit pattern, rather than the DUT's fixed-point significand
// multiply/shift), so a bug shared between DUT and test reference is unlikely.
//
// real_to_fp16/real_to_fp32 only handle zero and the *normal* range of their
// target format — sufficient for every test value in this project's
// testbenches (small integers, halves, simple fractions). Subnormal test
// inputs are hand-encoded as literal bit patterns instead (documented at each
// use site), since subnormal encoding needs shift logic these helpers don't
// implement. fp16_to_real/fp32_to_real decode the full range including
// subnormals, for turning DUT outputs back into readable values in $display.

function [15:0] real_to_fp16;
    input real v;
    reg [63:0] dbits;
    reg        dsign;
    reg [10:0] dexp;
    reg [51:0] dfrac;
    integer    unbiased;
    begin
        dbits = $realtobits(v);
        dsign = dbits[63];
        dexp  = dbits[62:52];
        dfrac = dbits[51:0];
        if (dexp == 11'd0 && dfrac == 52'd0)
            real_to_fp16 = {dsign, 15'd0};
        else begin
            unbiased     = dexp - 1023;
            real_to_fp16 = {dsign, unbiased[4:0] + 5'd15, dfrac[51:42]};
        end
    end
endfunction

function [31:0] real_to_fp32;
    input real v;
    reg [63:0] dbits;
    reg        dsign;
    reg [10:0] dexp;
    reg [51:0] dfrac;
    integer    unbiased;
    begin
        dbits = $realtobits(v);
        dsign = dbits[63];
        dexp  = dbits[62:52];
        dfrac = dbits[51:0];
        if (dexp == 11'd0 && dfrac == 52'd0)
            real_to_fp32 = {dsign, 31'd0};
        else begin
            unbiased     = dexp - 1023;
            real_to_fp32 = {dsign, unbiased[7:0] + 8'd127, dfrac[51:29]};
        end
    end
endfunction

function real fp16_to_real;
    input [15:0] bits;
    reg        s;
    reg [4:0]  e;
    reg [9:0]  f;
    integer    unbiased;   // must be signed integer before feeding **, else
                            // e-15 computes in unsigned context and wraps
    begin
        s = bits[15]; e = bits[14:10]; f = bits[9:0];
        unbiased = e - 15;
        if (e == 5'd0 && f == 10'd0)
            fp16_to_real = s ? -0.0 : 0.0;
        else if (e == 5'd0)
            fp16_to_real = (s ? -1.0 : 1.0) * (f / 1024.0) * (2.0 ** -14);
        else
            fp16_to_real = (s ? -1.0 : 1.0) * (1.0 + f / 1024.0) * (2.0 ** unbiased);
    end
endfunction

function real fp32_to_real;
    input [31:0] bits;
    reg         s;
    reg [7:0]   e;
    reg [22:0]  f;
    integer     unbiased;  // see fp16_to_real: must be signed before **
    begin
        s = bits[31]; e = bits[30:23]; f = bits[22:0];
        unbiased = e - 127;
        if (e == 8'd0 && f == 23'd0)
            fp32_to_real = s ? -0.0 : 0.0;
        else if (e == 8'd0)
            fp32_to_real = (s ? -1.0 : 1.0) * (f / 8388608.0) * (2.0 ** -126);
        else
            fp32_to_real = (s ? -1.0 : 1.0) * (1.0 + f / 8388608.0) * (2.0 ** unbiased);
    end
endfunction
