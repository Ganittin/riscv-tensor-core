# riscv-tensor-core

[![test](https://github.com/Ganittin/riscv-tensor-core/actions/workflows/test.yml/badge.svg)](https://github.com/Ganittin/riscv-tensor-core/actions/workflows/test.yml)

An fp16 tensor core written in Verilog for a RISC-V system: a 16×16 array of fp16-multiply / fp32-accumulate MAC cells fed by a double-buffered scratchpad, with ECC SECDED correction and Fletcher-32 checksum validation on every incoming data strip.

**Status:** all testbenches pass in simulation; FPGA synthesis not yet closed.

**Run tests:** `make test` (needs Icarus Verilog)

RISC-V vector matmul → RTL tensor core, built from scratch, no shortcuts.

## Trajectory

```
RVV assembly (vfmacc.vf)
  → tiled GEMM (j-outer, accumulators never spill)
    → Hamming-SECDED ECC (per-element, corrects single-bit DMA flips in-flight)
      → Fletcher-32 checksummed A/B-strip validation (every strip, every time)
        → RTL MAC cell (acc <= acc + a*b; now exact wide fixed-point accumulate, rounded once)
          → 16x16 MAC array (256 cells, generate/genvar, 512 FLOPs/cycle)
            → scratchpad SRAM (1KB, 512 bits/cycle, dual-port)
              → control FSM (double-buffered: loader + compute run concurrently)
                → tensor_core top-level (all blocks wired, firing)
                  → multi-tile loop (one start = whole M×N×K job, K-chunks accumulate)
```

## RTL (Verilog)

|file|what it is|
|-|-|
|`fp16_mul.v`|combinational fp16 × fp16 → fp32 multiplier, full IEEE 754 half-precision (zero/subnormal/inf/NaN) — exact, no rounding needed (an 11×11-bit significand product always fits fp32's 23-bit mantissa)|
|`fp32_add.v`|combinational fp32 + fp32 → fp32 adder, round-to-nearest-even, full subnormal support both directions, full specials — no longer in the MAC datapath (see `mac_cell.v`), kept as a verified standalone unit|
|`acc_round.v`|signed wide fixed-point (LSB 2^-48) → fp32, round-to-nearest-even — the MAC's single rounding step; no overflow or subnormal branch needed, since neither can occur for fp16 dot products|
|`mac_cell.v`|single MAC atom — `fp16_mul` (exact) aligned into an 80-bit fixed-point frame, summed exactly in a 93-bit carry-save accumulator (a sum word and a carry word, so no carry chain in the loop), rounded to fp32 once by `acc_round`; inf/NaN tracked in a side register with the old per-step fp32 priority rules; async reset, sync clear, en gate|
|`mac_array.v`|parameterized ROWS×COLS array of mac_cell (default 4×4) — smaller stepping stone to `mac_array16.v`|
|`mac_array16.v`|16×16 array of mac_cell — 256 parallel MACs, generate/genvar stencil|
|`mac_array16_expanded.v`|fully elaborated version — 2075 lines, 8192 flip-flops, 256 multiplier trees (generated artifact, gitignored — not checked in)|
|`fletcher32.v`|combinational Fletcher-32 checksum over one strip (A or B) — bit-identical to `sw/matmul_checked.c`, but computed as two end-around-carry adder trees (no `%`, no running-sum chain), instantiated twice in `tensor_core.v`|
|`ecc_secded.v`|extended-Hamming SECDED word decoder (`ecc_decode_word`) + per-element row wrapper (`ecc_decode_row`, generate/genvar over 16 lanes like `mac_array16.v`) — corrects single-bit DMA flips before `fletcher32`/`scratchpad` ever see the data, instantiated twice (A, B) in `tensor_core.v`|
|`scratchpad.v`|double-buffered dual-port SRAM — 2*K-deep banks (wr_buf/rd_buf select) + per-slot A/B-strip validity, DMA write port + registered MAC read port|
|`fsm.v`|control FSM — independent loader (LOAD into shadow bank, drops corrupt A/B-strips, records which k's as a_bad_mask/b_bad_mask, and which k's ECC silently fixed as a_corrected_mask/b_corrected_mask) + compute (CLEAR→PRIME→COMPUTE→DRAIN→DONE) blocks, synced by a shadow_valid/consume handshake; one `start` runs a whole M×N×K job — the loader requests each K-chunk itself (`dma_req` + `ld_m`/`ld_n`/`ld_k`), compute skips `clear` between a C tile's K-chunks|
|`tensor_core.v`|top-level — FSM + scratchpad + mac_array16 + fletcher32 + ecc_secded + output register; `m_tiles`/`n_tiles`/`k_tiles` in, one `done` per C tile tagged `tile_m`/`tile_n` out|

## Testbenches

|file|tests|
|-|-|
|`fp16_mul_tb.v`|normal×normal, zero (all sign combos), infinity (incl. 0×inf invalid), NaN payload propagation (both operands, sign kept), subnormal×normal, subnormal×subnormal|
|`fp32_add_tb.v`|normal add/subtract, zero (all sign combos incl. cancellation forcing +0), infinity/NaN, catastrophic cancellation (deep renormalize shift), round-to-nearest-even non-tie (both directions) and exact-tie (both parities, independently derived from the IEEE definition, not traced from the RTL), subtraction on and just either side of a tie, zero + the subnormal 2^-127, subnormal (exact sum, graduation to smallest normal), overflow to infinity|
|`acc_round_tb.v`|zero, ±1 LSB, ties to even (both parities, incl. a tie on the 2^-48 LSB itself), rounding carry into the exponent, largest magnitudes, 50000 random values of random magnitude — against `acc_ref.vh`'s remainder-vs-half reference (a different method than the RTL's guard/sticky)|
|`mac_cell_tb.v`|accumulation, tile clear, en hold, async reset; `2^30 + 1 - 2^30 = 1` (per-step fp32 gives 0); 3000 random dot products over the full fp16 range incl. subnormals, checked every step against an exact integer reference rounded once (`acc_ref.vh`, which decodes fp16 itself rather than going through `fp16_mul`); inf/NaN payload propagation and stickiness, inf + -inf and 0 × inf invalid, clear resets the side state|
|`mac_array_tb.v`|4×4 array: 4 k-step matmul checked per cell, then a second tile (`A*2I`) after clear — fp16/fp32 vectors|
|`mac_array16_tb.v`|16×16 matmul, `A*I=A`, `A*2I=2A`, tile boundary — fp16/fp32 vectors|
|`scratchpad_tb.v`|DMA fill all K slices, MAC read each slice, bandwidth, A/B-strip validity readback|
|`fsm_tb.v`|self-checking: asserts the compute state sequence (IDLE→CLEAR→PRIME→COMPUTE→DRAIN→DONE→IDLE), exactly K contiguous accumulate pulses, K loader writes with `dma_k` in order, clear/drain/done ordering and the `load_ready` handshake; prints a cycle-accurate trace|
|`fletcher32_tb.v`|known row → known checksum, single-bit corruption changes it, ones'-complement "negative zero" edge cases (all-`0xFFFF` row, s0 wrapping to exactly 65535, carry-heavy row), and 20000 random rows (biased toward `0x0000`/`0xFFFF`/`0xFFFE`/`0x0001`) against the `% 65535` reference|
|`ecc_secded_tb.v`|known word → clean decode, single-bit flip on a data position (corrected), single-bit flip on a parity position (corrected), single-bit flip on the overall-parity bit itself (corrected, data unaffected), two-bit flip (uncorrectable)|
|`tensor_core_tb.v`|integration: FSM + scratchpad + mac_array16 + drain, driven through the real DMA interface end-to-end|
|`tensor_core_double_buffer_tb.v`|two tiles back-to-back via `load_ready`: correctness of both results, measured done-to-done latency proving tile B's LOAD overlapped tile A's compute, and a negative case confirming a premature 3rd `start` is dropped|
|`tensor_core_checksum_tb.v`|six tiles back-to-back, each a different corruption pattern: B-only, A-only, A+B on the *same* k (dropped exactly once, not double), clean, A+B on two *different* k's (proves `a_bad_mask`/`b_bad_mask` disambiguate this from the same-k case — `popcount` differs: 1 vs 2), and B bad at k=K-1 (regression test for a real off-by-one bug caught during development) — each verifies the excluded k-term(s), the exact bad-k bit position(s), identical no-stall latency across all six, and a clean reset after three corrupted tiles in a row|
|`tensor_core_ecc_tb.v`|five tiles back-to-back, each a different bit-error pattern injected into the ECC-encoded DMA bus itself (not the checksum reference): clean, a single-bit flip on one A element (corrected in-flight, result unchanged, `a_corrected_mask` set, nothing dropped), a single-bit flip on one B element (mirrored), a two-bit flip within one element (uncorrectable, falls through to the existing drop path), and two *separate* single-bit flips in two *different* elements in the same transfer (both corrected independently — the exact case whole-row ECC coding would have failed) — all five prove identical no-stall latency|
|`tensor_core_multi_tile_tb.v`|one `start` per job, with a DMA model answering `dma_req`: a 2×3×3-tile job (32×48 C, K=48) checks every C tile (accumulators carry across K-chunks, reset between tiles), tile order and chunk-request order, masks ORed across chunks with exact `dropped_terms` — including A bad at row 3 of chunk 0 + B bad at row 3 of chunk 2 (masks look like one same-k drop, `dropped_terms`=2) next to the true same-k case (=1) — ECC corrections inside a multi-chunk tile, identical done-to-done gaps (no stall), `load_ready` low for the whole job, a mid-job `start` ignored, then a back-to-back 1×2×2 job|

### Fuzzing (cocotb + numpy)

`tb/fuzz/` runs random and directed corner cases through `fp16_mul`, `fp32_add`, `acc_round` and `mac_cell`, 1M vectors each by default, and compares every result bit for bit. Expected values come from the CPU's own IEEE 754 arithmetic through numpy, and that reference is itself checked against exact rational arithmetic at the start of every run. Inputs are aimed at subnormals, overflow, signed zeros, rounding ties, near-total cancellation, inf/NaN and the accumulator's 4096-term limit. Each case is counted, and a run of 100k vectors or more fails if any of them was never hit.

```bash
pip install -r tb/fuzz/requirements.txt
make fuzz                                       # every unit, 1M vectors each
make fuzz FUZZ_ARGS="-n 10M --dut fp32_add"     # one unit, longer
make fuzz FUZZ_ARGS="--seed 7"                  # repeat a run
```

On Windows, use a Python from python.org (`make fuzz PYTHON=path/to/python.exe`): the Microsoft Store build can't be loaded by the simulator.

### Formal proofs (SymbiYosys)

`formal/` proves properties for every possible input instead of testing some of them.

`ecc_secded.v`:

- **`ecc_decode_word`**: for all 65536 data words, no flips decodes cleanly, any single flip of the 22 bits is corrected and reported, and any two flips are reported as uncorrectable. Valid codewords come from a hand-written parity table, not from the decoder's own loops.
- **`ecc_decode_row`**: for any bus contents, a row is exactly 16 of those proven words on their own slices, with the row flags the OR of the lanes'.

Three or more flips are outside what SECDED guarantees: a cover trace shows three flips being "corrected" into wrong data, which is what the Fletcher-32 check behind it is for.

`fsm.v`, on every clock cycle forever, for any inputs (start at any time, any job shape, any strip bad or corrected, reset at any moment), at K=4 and at the real K=16:

- **requests**: one `dma_req` per chunk, in k-then-n-then-m order, matching the job sampled at `start`
- **writes**: K rows in order right after each `dma_req`, all into one bank
- **banks**: a write never lands in a bank holding a chunk that hasn't finished accumulating
- **accumulates**: exactly K per chunk, back to back, reading rows 0..K-1 of the right bank; `clear` only before a C tile's first chunk
- **results**: one `done` per C tile, in order, with the right `tile_m`/`tile_n`, masks and `dropped_terms`
- **no deadlock**: every wait is bounded

`mac_cell.v`: the carry-save cell has the same total, inf/NaN state and `acc` output as the single-register version it replaced (kept as `formal/mac_cell_ref.v`), on every cycle forever, for any `a`, `b`, `clear` and `en`. The solver can't match two different 93-bit adder structures by itself, so `formal/mac_cell_props.vh` gives it the reason one bit at a time: at every bit position, both versions have the same number of carries coming in. This shows the rewrite changed nothing; that the arithmetic itself is right is what the testbench and fuzzer check.

For `fsm.v`, a small reference model runs beside the FSM and every output is checked against it. The properties live in `formal/fsm_props.vh`, pulled into `fsm.v` only under `` `ifdef FORMAL `` (so they can see internal state; simulation and synthesis never see them). Planting either of the two real FSM bugs from this project's history (completion on `ld_cnt==K`, masks updating at `consume`) makes a proof fail from reset within 17 cycles. The proof also shows a finished chunk never has to wait for compute: the loader is always 2 cycles behind, which is the chunk-throughput gap below.

```bash
pip install -r formal/requirements.txt
make formal                                       # about a minute
```

## RVV Software (C + RISC-V Vector Intrinsics)

|file|what it is|
|-|-|
|`matmul_rvv.c`|baseline RVV matmul — vfmacc.vf, scalar ref, verify|
|`bench/matmul_bench.c`|scalar vs RVV benchmark N=16..512|
|`bench/matmul_bench2.c`|+ tiled v1 (k-outer, C spills — slower, instructive)|
|`bench/matmul_bench3.c`|+ tiled v2 (j-outer, accumulators never spill)|
|`matmul_checked.c`|Fletcher-32 checksum on every B strip — abort + free on mismatch|

## Build

```bash
# RVV software (needs riscv64-linux-gnu-gcc + qemu-riscv64)
riscv64-linux-gnu-gcc -march=rv64gcv -mabi=lp64d -O2 -o matmul_bench3 sw/bench/matmul_bench3.c -lm
qemu-riscv64 -cpu rv64,v=true,vlen=256 -L /usr/riscv64-linux-gnu ./matmul_bench3

# RTL simulation (needs iverilog) — compiles and runs every testbench,
# exits nonzero if any fail
make test
make test-fsm        # one testbench (names listed in the Makefile)

# by hand: sources in rtl/, testbenches in tb/
# (-I tb is needed for testbenches that `include "fp_test_utils.vh")
iverilog -g2012 -I tb -o fp16_mul_sim rtl/fp16_mul.v tb/fp16_mul_tb.v && vvp fp16_mul_sim
iverilog -g2012 -I tb -o fp32_add_sim rtl/fp32_add.v tb/fp32_add_tb.v && vvp fp32_add_sim
iverilog -g2012 -I tb -o acc_round_sim rtl/acc_round.v tb/acc_round_tb.v && vvp acc_round_sim
iverilog -g2012 -I tb -o mac_cell_sim rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v tb/mac_cell_tb.v && vvp mac_cell_sim
iverilog -g2012 -I tb -o mac_array_sim rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v rtl/mac_array.v tb/mac_array_tb.v && vvp mac_array_sim
iverilog -g2012 -I tb -o mac16_sim rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v rtl/mac_array16.v tb/mac_array16_tb.v && vvp mac16_sim
iverilog -g2012 -I tb -o scratch_sim rtl/scratchpad.v tb/scratchpad_tb.v && vvp scratch_sim
iverilog -g2012 -I tb -o fsm_sim rtl/fsm.v tb/fsm_tb.v && vvp fsm_sim
iverilog -g2012 -I tb -o fletcher32_sim rtl/fletcher32.v tb/fletcher32_tb.v && vvp fletcher32_sim
iverilog -g2012 -I tb -o ecc_secded_sim rtl/ecc_secded.v tb/ecc_secded_tb.v && vvp ecc_secded_sim
iverilog -g2012 -I tb -o tensor_core_sim rtl/ecc_secded.v rtl/fletcher32.v rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v rtl/mac_array16.v rtl/scratchpad.v rtl/fsm.v rtl/tensor_core.v tb/tensor_core_tb.v && vvp tensor_core_sim
iverilog -g2012 -I tb -o double_buffer_sim rtl/ecc_secded.v rtl/fletcher32.v rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v rtl/mac_array16.v rtl/scratchpad.v rtl/fsm.v rtl/tensor_core.v tb/tensor_core_double_buffer_tb.v && vvp double_buffer_sim
iverilog -g2012 -I tb -o checksum_sim rtl/ecc_secded.v rtl/fletcher32.v rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v rtl/mac_array16.v rtl/scratchpad.v rtl/fsm.v rtl/tensor_core.v tb/tensor_core_checksum_tb.v && vvp checksum_sim
iverilog -g2012 -I tb -o ecc_int_sim rtl/ecc_secded.v rtl/fletcher32.v rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v rtl/mac_array16.v rtl/scratchpad.v rtl/fsm.v rtl/tensor_core.v tb/tensor_core_ecc_tb.v && vvp ecc_int_sim
iverilog -g2012 -I tb -o multi_tile_sim rtl/ecc_secded.v rtl/fletcher32.v rtl/fp16_mul.v rtl/acc_round.v rtl/mac_cell.v rtl/mac_array16.v rtl/scratchpad.v rtl/fsm.v rtl/tensor_core.v tb/tensor_core_multi_tile_tb.v && vvp multi_tile_sim
```

## Known issues / next

* ~~**fence-post**~~ — fixed: FSM has a PRIME state between CLEAR and COMPUTE
that lets the scratchpad's registered read catch up (`k_step=0` presented with
`en=0` for one cycle) before the first accumulate fires. Verified cycle-by-cycle
against `fsm_tb.v` — exactly K accumulates, no 17th pulse.
* ~~**Double buffering**~~ — done: `fsm.v` splits into an independent loader
(LOAD into a shadow scratchpad bank) and compute (CLEAR→PRIME→COMPUTE→DRAIN→DONE)
block, synced by a depth-1 `shadow_valid`/`consume` handshake. A second `start`
is accepted (via the new `load_ready` output) as soon as the loader is free,
letting tile N+1's LOAD run concurrently with tile N's compute — verified in
`tensor_core_double_buffer_tb.v` with a measured done-to-done latency well under
a single tile's latency, plus a negative case proving a premature 3rd `start` is
dropped rather than corrupting the shadow bank. Costs one extra handshake cycle
per tile (27→28 cycles for a single isolated tile) — negligible next to hiding
the ~17-cycle LOAD phase.
* ~~**A/B-strip checksum validation**~~ — done: `fletcher32.v` checks every A-strip
and every B-strip against companion `dma_a_checksum`/`dma_b_checksum` on every
LOAD cycle (`tensor_core.v`). A mismatch on either operand is dropped —
excluded from the accumulate via the scratchpad's per-slot
`valid_flat_a`/`valid_flat_b` (`scratchpad.v`), ANDed together before gating the
MAC array's enable — and the loader keeps sliding through the remaining
k-steps; no stall, no retry, no whole-tile abort. `a_bad_mask`/`b_bad_mask`
record exactly *which* k's were dropped per operand (bit k set = that strip
failed), not just how many — a scalar count can't disambiguate "1 k bad on
both operands" from "2 different k's each bad on one operand" (both give the
same counts but a different number of terms actually missing from the sum);
`popcount(a_bad_mask | b_bad_mask)` resolves this exactly. Both masks are
valid alongside `result`/`done` with equal standing — not a footnote to check
only on suspicion, part of the tile's result contract. This is an intentional,
different-by-design behavior from `sw/matmul_checked.c`'s abort-and-free-on-
mismatch, not a compromise on it: the software path is zero-tolerance batch
validation, the hardware path is graceful degradation with an honest
accounting, so one corrupted strip never becomes the price of stalling the
whole pipeline. Verified in `tensor_core_checksum_tb.v` across six back-to-back
tiles, including the disambiguation case (A and B bad on different k's — proven
distinct from the same-k case via popcount) and a dedicated regression test for
a real bug caught during development: gating the mask write on raw `ld_cnt`
instead of the registered `we_a`/`dma_k` silently never checked k=K-1 at all
(a scalar count couldn't reveal this either — it just quietly undercounted).
Fixed by gating on `we_a`/`we_b`/`dma_k` (matching `scratchpad.v`'s own write
timing) and detecting load-completion on `ld_cnt==K+1` rather than `K`, to give
the final bit's non-blocking write one cycle to settle before the shadow
snapshot reads it — costs one more cycle per tile (39→40 for a single isolated
tile), same kind of accepted cost as the double-buffering handshake cycle.
* ~~**ECC (SECDED) correction**~~ — done: checksum can only detect corruption
and drop the term; it can't fix anything, and `dma_a_row`/`dma_b_row` used to
fan out to `fletcher32` and `scratchpad` on the exact same wire, same cycle —
if the bus glitched, both the checker and the storage saw the identical
already-damaged bits, and checksum only caught it because
`dma_a_checksum`/`dma_b_checksum` arrived on separate wires. `ecc_secded.v`
closes this: each of the 16 elements in a strip gets its own extended-Hamming
SECDED code (22-bit codeword per 16-bit word — 5 Hamming parity bits + 1
overall-parity bit for double-error detection), decoded and corrected
*before* `fletcher32`/`scratchpad` ever see the data. Per-element granularity
was chosen over one code across the whole 256-bit row specifically because
whole-row coding only guarantees fixing one bit-flip per transfer — two
independent single-bit hits landing in two different elements in the same
256-bit transfer is a realistic noise scenario on a bus this wide, and
whole-row coding would see that as 2 total errors and drop the whole thing
(exactly the failure mode real memory/DMA ECC avoids by protecting at word
granularity); the 37% bus overhead this costs is a transient DMA-wire cost,
not a storage cost, since decoded data is still only `DATA_W` bits by the
time it reaches the scratchpad. A double-bit (uncorrectable) error falls
through unchanged to the existing checksum drop-and-slide path — `a_strip_ok
= (checksum match) && !a_ecc_uncorrectable`, so the two backstops combine
rather than compete. `a_corrected_mask`/`b_corrected_mask` (same
latch/capture machinery as `a_bad_mask`/`b_bad_mask`, mirrored) record
exactly which k's had a single-bit error silently fixed — not dropped,
result still correct, but worth watching: a rising single-bit-correction
rate on one channel is the same early-warning signal real ECC-DRAM error
counters expose, invisible without it since every tile would otherwise
complete with the right answer and unchanged latency. Verified in
`ecc_secded_tb.v` (unit-level: clean, data-bit flip, parity-bit flip,
overall-parity-bit flip, two-bit flip) and `tensor_core_ecc_tb.v` (five
tiles, including the two-different-elements case that proves the
per-element-granularity decision). Adds zero cycles of latency — ECC decode
is purely combinational, ahead of the checksum comparison in the same cycle.
* ~~**FP16 multiplier**~~ — done: integer `a*b`/`acc+product` in `mac_cell.v`
replaced with `fp16_mul.v` (fp16×fp16→fp32) + `fp32_add.v` (fp32+fp32→fp32),
both combinational, same single-cycle interface — no FSM/timing changes
anywhere else in `tensor_core.v`, since scratchpad/fletcher32/ecc_secded all
already treated `DATA_W`-wide data as opaque bits, not integers. Full IEEE 754
half-precision, not a simplified subset: the multiply turns out to be
*exact* (an 11×11-bit significand product always fits fp32's 23-bit mantissa,
and fp16's widest possible exponent range sits well inside fp32's), so all
rounding lives in the adder — round-to-nearest-even, correct subnormal
support on both inputs and the result (gradual underflow), full NaN-payload
propagation and inf/zero special-casing. Two real bugs found and fixed during
development, both in `fp32_add.v`: (1) a leading-one bit-scanner used its
"not found yet" sentinel value at the exact index that also happens to be the
legitimate carry-out bit position, so a genuine carry-out got silently
clobbered by the next lower set bit — fixed with an explicit `found` flag
instead of an overloaded sentinel; (2) the special-case priority order had
`exact_zero` (computed from the general datapath, which decodes every operand
"as if normal" regardless of class) checked *before* the NaN/inf checks, so
`+inf + -inf` coincidentally summed to zero in that bogus arithmetic and
returned `+0` instead of the required NaN — fixed by moving NaN/inf checks
first. Verified via `fp16_mul_tb.v` and `fp32_add_tb.v` (expected values for
the fp32 adder's rounding-tie tests are derived directly from the IEEE 754
nearest-representable-neighbor definition, independently of the RTL's own
bit manipulation, so a conceptual mistake in the adder couldn't just be
repeated in its own "expected" value), then end-to-end through every
existing integration testbench with fp16-encoded vectors — zero cycle-count
regressions anywhere (fp16_mul/fp32_add are purely combinational, same as
the integer path they replaced).
* ~~**`fp32_add` rounding and zero handling**~~ — two bugs found by the
`tb/fuzz/` fuzzer and fixed (the unit was already out of the MAC datapath):
(1) the sticky bit was only applied after the add/subtract. Bits lost in
alignment mean the small operand is slightly *more* than its aligned value,
so when subtracting, the result is slightly *less*; rounding it as slightly
more was off by 1 ULP next to a tie. Sticky is now ORed into the small
operand first. (2) zero decodes as 1.0×2^-127, so adding it to the subnormal
2^-127 of opposite sign looked like exact cancellation and returned 0; zero
operands are now checked before `exact_zero`. Both are regression cases in
`fp32_add_tb.v`.
* ~~**Multi-tile loop**~~ — done: one `start` now runs a whole job of
`m_tiles`×`n_tiles` C tiles, each accumulated over `k_tiles` K-chunks
(sampled at `start`). The loader walks chunks itself — k innermost, then n,
then m — and asks for each with a one-cycle `dma_req` plus `ld_m`/`ld_n`/`ld_k`;
the DMA puts that chunk's K rows on the bus over the next K cycles (the same
timing a bare `start` always implied). Each chunk carries first/last tags
through the shadow handshake: the first chunk of a C tile pulses `clear`,
later ones run the same CLEAR state with `clear` low so the accumulators
carry over, and only the last chunk goes on to DRAIN/DONE. Double buffering
carries across every chunk boundary, so a job streams at a constant 20
cycles per chunk. Per C tile, the bad/corrected masks are ORed across its
chunks and `dropped_terms` sums `popcount(a_bad|b_bad)` per chunk — the OR
alone reintroduces exactly the ambiguity the masks were added to remove (A
bad at row 3 of one chunk and B bad at row 3 of another look like a single
same-k drop). A 1×1×1 job is cycle-for-cycle the old single-tile behavior
(still 40 cycles start→done). Also fixed along the way: the masks used to
update at `consume`, which with back-to-back tiles is the same edge `done`
rises — so `done` reported the *next* tile's masks (invisible to the old
testbenches, whose back-to-back case had no corruption). Masks,
`dropped_terms` and `tile_m`/`tile_n` now latch on the same edge as
`result`. Verified in `tensor_core_multi_tile_tb.v`, and mutation-checked:
always pulsing `clear`, not summing `dropped_terms`, not ORing the masks, or
accepting a mid-job `start` each make it fail.
* **Chunk throughput** — a chunk takes 20 cycles for 16 accumulates (80% MAC
utilization): the loader's K+1 settle cycle and the shadow handshake
aren't hidden. Overlapping the next chunk's LOAD start with the current
one's tail would close most of the gap.
* **FPGA synthesis** — first pass done (Yosys + nextpnr, Lattice ECP5-85k,
each block between registers): `fp16_mul` 56 MHz, `fp32_add` 19.5 MHz,
`mac_cell` 18.2 MHz — the fp32 accumulate loop is the critical path. The
full 16×16 array (~420k ECP5 LUTs, 256 multipliers) doesn't fit an ECP5-85k
(84k LUTs, 156 multipliers); on Xilinx it's ~320k LUTs. Next: decide the
accumulator scheme (interleaved partial sums vs wide fixed-point
accumulate) so the MAC can be pipelined, then pick an array size and part.
* ~~**Wide accumulator**~~ — done (step 1 of 3): `acc <= fp32_add(acc, a*b)`
put a full IEEE add inside a one-cycle feedback loop, and a loop can't be
pipelined — a P-stage adder only accepts a new add every P cycles, since
each add needs the previous result. But fp16 is tiny: every finite fp16×fp16
product is an exact multiple of 2^-48 below 2^32, so it fits exactly in 80
bits of fixed point. `mac_cell.v` now shifts `fp16_mul`'s exact product into
that frame and sums in a 93-bit accumulator (80 + 12 guard bits for the
4096-term job maximum + sign) — plain integer addition, no error — and
`acc_round.v` rounds to fp32 once on the way out. With fp16 inputs the sum
can never overflow fp32 or come out subnormal, so that rounding is simpler
than `fp32_add`'s. Results are now the exact sum rounded once:
order-independent (identical however K is chunked) and never less accurate
than before — run against the old per-step cell, the new random test
disagreed on ~44k of ~97k steps (1 ULP, mostly), and `2^30 + 1 - 2^30`
gave 0 instead of 1. Inf/NaN live in a side register with the exact
priority rules `fp32_add` applied per step, so special-value behavior is
unchanged (the old cell passes the new inf/NaN tests too). All integration
tests unchanged, same cycle counts. Still single-cycle: 18.2 → 25.8 MHz on
ECP5, and the critical path is no longer the loop — it's multiply→align
(~30 MHz alone) and the drain-time rounding (~26 MHz alone), both
feed-forward. Costs 93 + 33 accumulator flops per
cell instead of 32, and a rounder per cell — a candidate for sharing across
cells, since it's only needed once per tile.
* ~~**Carry-save accumulator**~~ — done (step 2 of 3): `acc_w <= acc_w + addend`
still rippled a carry through 93 bits every cycle. `mac_cell.v` now keeps the
total as two registers, `acc_s + acc_c`, and a 3:2 compressor (one full adder
per bit) folds each product in, so the loop is one full adder deep at any
width. The one real 93-bit add sits after the loop, in front of `acc_round`.
Negating a product is `~x + 1`, and the `+1` goes in the carry word's empty
bit 0, which removes a second 93-bit carry chain. Same results, same cycle
counts; proven equal to the old cell for every input (`make formal`). On
ECP5, one cell, three place-and-route seeds each with the same tools:
26.5–27.4 → 34.8–36.0 MHz, 93 more flops, slightly fewer LUTs (1981 → 1948).
Next: pipeline multiply/align and the final add/rounding (step 3), which are
now all that's left in the way and all feed-forward.
* ~~**Fletcher-32 timing**~~ — done: the original `% 65535` loop unrolled
into 32 chained 32-bit dividers per instance (118 LUT6 levels; a single
instance was too big to place and route). Since 2^16 ≡ 1 (mod 65535), a
16-bit end-around-carry add *is* addition mod 65535 — but that alone only
reached 111 levels, because the real problem was the running-sum chain,
not the modulo. Rewritten as s0 = Σ wᵢ and s1 = Σ (16−i)·wᵢ, with each
constant multiply a set of 16-bit rotates (again 2^16 ≡ 1), so both are
adder trees: 49 levels, 27.9 MHz placed and routed on ECP5 — no longer on
the critical path. Ones'-complement's second zero (`0xFFFF`) is folded to 0
at the output, so the checksum is still bit-identical to the software
reference; `fletcher32_tb.v` now targets exactly that case plus 20000
biased random rows.

## Principles

* Never copy matrix data. Tiles are pointer windows into original allocations.
* Validate every B strip on every access. No lazy caching of checksums.
Implemented at both layers: `sw/matmul_checked.c` validates B in software
(abort + free the whole result on any mismatch); `fletcher32.v`/`fsm.v` validate
*both* A and B in the RTL layer (drop the corrupt strip, keep computing, report
per-operand bitmasks of exactly which k's) — see "Known issues / next" above
for why the two differ.
* Fix what can be fixed before dropping what can't. `ecc_secded.v` corrects
single-bit DMA corruption in-flight, closing the gap where `fletcher32` and
`scratchpad` used to see the exact same possibly-corrupted wire; checksum
mismatch and ECC's own uncorrectable flag then combine as a deterministic
backstop for anything ECC can't fix — Hamming SECDED's double-error detection
is mathematically guaranteed, not dependent on Fletcher-32 collision
resistance alone.
* Accumulators never spill to memory mid-computation.
* Scratchpad bandwidth designed to exactly saturate MAC array input width.

