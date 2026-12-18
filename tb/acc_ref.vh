// ── exact fp16-dot-product reference helpers ─────────────────────────────────
// `included by testbenches that check the wide-accumulator MAC (mac_cell.v,
// acc_round.v). Deliberately a different method than the RTL:
//   * fp16 is decoded straight from its bit fields (the RTL goes through
//     fp16_mul's normalized fp32 product and shifts that into place)
//   * products are summed as plain 128-bit integers in units of 2^-48
//   * rounding compares the dropped remainder against exactly one half
//     (the RTL uses a normalize shift + guard/sticky bits)
// so a conceptual mistake in the RTL can't just be repeated here.

// fp16 a*b as a signed integer in units of 2^-48 (finite inputs only).
// value(h) = M * 2^(E-25) with M = {e!=0, frac}, E = max(e,1), so the
// product is Ma*Mb * 2^(Ea+Eb-50) = (Ma*Mb << (Ea+Eb-2)) * 2^-48.
function signed [127:0] ref_prod;
    input [15:0] a, b;
    reg   [127:0] ma, mb, m;
    integer ea, eb;
    begin
        ma = (a[14:10] == 0) ? a[9:0] : (1024 + a[9:0]);
        mb = (b[14:10] == 0) ? b[9:0] : (1024 + b[9:0]);
        ea = (a[14:10] == 0) ? 1 : a[14:10];
        eb = (b[14:10] == 0) ? 1 : b[14:10];
        m  = (ma * mb) << (ea + eb - 2);
        ref_prod = (a[15] ^ b[15]) ? -$signed(m) : $signed(m);
    end
endfunction

// round a signed integer (units of 2^-48) to fp32, ties to even
function [31:0] ref_round;
    input signed [127:0] v;
    reg   [127:0] mag, q, rem, half;
    reg           s;
    integer       p, k, sh;
    begin
        if (v == 0)
            ref_round = 32'd0;
        else begin
            s   = (v < 0);
            mag = s ? -v : v;
            p = 0;
            for (k = 0; k < 128; k = k + 1)
                if (mag[k]) p = k;
            if (p <= 23) begin
                q = mag << (23 - p);                   // exact, nothing dropped
            end else begin
                sh   = p - 23;
                q    = mag >> sh;
                rem  = mag - (q << sh);
                half = 128'd1 << (sh - 1);
                if (rem > half || (rem == half && q[0]))
                    q = q + 1;
                if (q[24]) begin                        // rounded up to 2^24
                    q = q >> 1;
                    p = p + 1;
                end
            end
            ref_round = {s, p[7:0] - 8'd48 + 8'd127, q[22:0]};
        end
    end
endfunction
