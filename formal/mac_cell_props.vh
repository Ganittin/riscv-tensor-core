// Proof that the carry-save mac_cell equals the single-register one
// (formal/mac_cell_ref.v), included inside mac_cell under `ifdef FORMAL.
// Both cells get the same inputs, with nothing assumed about them except a
// reset at the start: any a and b, any clear/en pattern, for any number of
// cycles. Sums past the 4096-term limit are covered too (both wrap mod 2^WIDE).

reg f_init = 1'b1;
always @(posedge clk) f_init <= 1'b0;
always @* if (f_init) assume (!rst_n);

wire [ACC_W-1:0]       ref_acc;
wire signed [WIDE-1:0] ref_acc_w;
wire signed [WIDE-1:0] ref_addend;
wire                   ref_spec;
wire [31:0]            ref_spec_val;
mac_cell_ref #(.DATA_W(DATA_W), .ACC_W(ACC_W), .GUARD(GUARD)) u_ref (
    .clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .a(a), .b(b),
    .acc(ref_acc), .st_acc_w(ref_acc_w), .st_addend(ref_addend),
    .st_spec(ref_spec), .st_spec_val(ref_spec_val)
);

// ── one step: the compressor adds the same amount the reference does ─────────
// The solver can't find this alone (it runs for minutes): two different
// 93-bit adder structures with nothing in common inside. So it gets the
// reason, bit by bit. x ^ y ^ (x + y) is the carry INTO each bit of an add.
// The reference gets its new total with three adds, the new cell with one plus
// the compressor's carry word. At every bit the carries coming in must be
// equal in number:
//     ref: k_acc + k_neg + k_add   ==   new: next_c + k_out
// True at bit 0 (both are p_sign), and if true at bit i then true at i+1,
// since both sides then add the same bits there.
wire [WIDE-1:0] f_new   = next_s + next_c;                  // new cell's next total
wire [WIDE-1:0] f_ref   = acc_w + ref_addend;               // reference's next total
wire [WIDE-1:0] f_k_acc = acc_s ^ acc_c ^ acc_w;            // acc_s + acc_c
wire [WIDE-1:0] f_k_neg = addend ^ ref_addend;              // ~x + 1
wire [WIDE-1:0] f_k_add = acc_w ^ ref_addend ^ f_ref;       // acc_w + addend
wire [WIDE-1:0] f_k_out = next_s ^ next_c ^ f_new;          // next_s + next_c
genvar fi;
generate for (fi = 0; fi < WIDE; fi = fi + 1) begin : f_bit
    always @(posedge clk) begin
        carries: assert ({1'b0, f_k_acc[fi]} + {1'b0, f_k_neg[fi]} + {1'b0, f_k_add[fi]}
                      == {1'b0, next_c[fi]} + {1'b0, f_k_out[fi]});
        sum:     assert (f_new[fi] == f_ref[fi]);
    end
end endgenerate

// ── every cycle: same total, same inf/NaN state, same output ────────────────
always @(posedge clk) if (!f_init) begin
    same_total:   assert (acc_w == ref_acc_w);
    same_special: assert (spec == ref_spec && spec_val == ref_spec_val);
    same_acc:     assert (acc == ref_acc);
end

// not vacuous: these all happen
reg f_was_pos = 1'b0;
always @(posedge clk) begin
    if (!rst_n || clear) f_was_pos <= 1'b0;
    else if (acc_w > 0)  f_was_pos <= 1'b1;
    if (!f_init && rst_n) begin
        cover (f_was_pos && acc_w < 0 && acc_c != 0 && !spec);  // total changes sign
        cover (acc_w == 0 && acc_s != 0);                       // zero held as x + (-x)
        cover (spec && spec_val[22:0] != 0);                    // NaN
    end
end
