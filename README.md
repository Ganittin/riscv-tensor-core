# riscv-tensor-core

RISC-V vector matmul → RTL tensor core, built from scratch, no shortcuts.

## Trajectory

```
RVV assembly (vfmacc.vf)
  → tiled GEMM (j-outer, accumulators never spill)
    → Fletcher-32 checksummed A/B-strip validation (every strip, every time)
      → RTL MAC cell (acc <= acc + a\*b)
        → 16x16 MAC array (256 cells, generate/genvar, 512 FLOPs/cycle)
          → scratchpad SRAM (1KB, 512 bits/cycle, dual-port)
            → control FSM (double-buffered: loader + compute run concurrently)
              → tensor\_core top-level (all blocks wired, firing)
```

## RTL (Verilog)

|file|what it is|
|-|-|
|`mac\_cell.v`|single MAC atom — registered accumulate, async reset, sync clear, en gate|
|`mac\_array16.v`|16×16 array of mac\_cell — 256 parallel MACs, generate/genvar stencil|
|`mac\_array16\_expanded.v`|fully elaborated version — 2075 lines, 8192 flip-flops, 256 multiplier trees|
|`fletcher32.v`|combinational Fletcher-32 checksum over one strip (A or B) — same algorithm as `sw/matmul\_checked.c`, instantiated twice in `tensor\_core.v`|
|`scratchpad.v`|double-buffered dual-port SRAM — 2*K-deep banks (wr\_buf/rd\_buf select) + per-slot A/B-strip validity, DMA write port + registered MAC read port|
|`fsm.v`|control FSM — independent loader (LOAD into shadow bank, drops corrupt A/B-strips, records which k's as a_bad\_mask/b\_bad\_mask) + compute (CLEAR→PRIME→COMPUTE→DRAIN→DONE) blocks, synced by a shadow\_valid/consume handshake|
|`tensor\_core.v`|top-level — FSM + scratchpad + mac\_array16 + fletcher32 + output register|

## Testbenches

|file|tests|
|-|-|
|`mac\_cell\_tb.v`|accumulation, tile clear, en hold, async reset|
|`mac\_array16\_tb.v`|16×16 matmul, A*I=A, A*2I=2A, tile boundary|
|`scratchpad\_tb.v`|DMA fill all K slices, MAC read each slice, bandwidth, A/B-strip validity readback|
|`fsm\_tb.v`|full state sequence, cycle-accurate trace|
|`fletcher32\_tb.v`|known row → known checksum, single-bit corruption changes it|
|`tensor\_core\_tb.v`|integration: FSM + scratchpad + mac\_array16 + drain, driven through the real DMA interface end-to-end|
|`tensor\_core\_double\_buffer\_tb.v`|two tiles back-to-back via `load\_ready`: correctness of both results, measured done-to-done latency proving tile B's LOAD overlapped tile A's compute, and a negative case confirming a premature 3rd `start` is dropped|
|`tensor\_core\_checksum\_tb.v`|six tiles back-to-back, each a different corruption pattern: B-only, A-only, A+B on the *same* k (dropped exactly once, not double), clean, A+B on two *different* k's (proves `a\_bad\_mask`/`b\_bad\_mask` disambiguate this from the same-k case — `popcount` differs: 1 vs 2), and B bad at k=K-1 (regression test for a real off-by-one bug caught during development) — each verifies the excluded k-term(s), the exact bad-k bit position(s), identical no-stall latency across all six, and a clean reset after three corrupted tiles in a row|

## RVV Software (C + RISC-V Vector Intrinsics)

|file|what it is|
|-|-|
|`matmul\_rvv.c`|baseline RVV matmul — vfmacc.vf, scalar ref, verify|
|`matmul\_bench.c`|scalar vs RVV benchmark N=16..512|
|`matmul\_bench2.c`|+ tiled v1 (k-outer, C spills — slower, instructive)|
|`matmul\_bench3.c`|+ tiled v2 (j-outer, accumulators never spill)|
|`matmul\_checked.c`|Fletcher-32 checksum on every B strip — abort + free on mismatch|

## Build

```bash
# RVV software (needs riscv64-linux-gnu-gcc + qemu-riscv64)
riscv64-linux-gnu-gcc -march=rv64gcv -mabi=lp64d -O2 -o matmul\_bench3 matmul\_bench3.c -lm
qemu-riscv64 -cpu rv64,v=true,vlen=256 -L /usr/riscv64-linux-gnu ./matmul\_bench3

# RTL simulation (needs iverilog)
iverilog -g2012 -o mac\_cell\_sim mac\_cell.v mac\_cell\_tb.v \&\& vvp mac\_cell\_sim
iverilog -g2012 -o mac16\_sim mac\_cell.v mac\_array16.v mac\_array16\_tb.v \&\& vvp mac16\_sim
iverilog -g2012 -o scratch\_sim scratchpad.v scratchpad\_tb.v \&\& vvp scratch\_sim
iverilog -g2012 -o fsm\_sim fsm.v fsm\_tb.v \&\& vvp fsm\_sim
iverilog -g2012 -o fletcher32\_sim fletcher32.v fletcher32\_tb.v \&\& vvp fletcher32\_sim
iverilog -g2012 -o tensor\_core\_sim fletcher32.v mac\_cell.v mac\_array16.v scratchpad.v fsm.v tensor\_core.v tensor\_core\_tb.v \&\& vvp tensor\_core\_sim
iverilog -g2012 -o double\_buffer\_sim fletcher32.v mac\_cell.v mac\_array16.v scratchpad.v fsm.v tensor\_core.v tensor\_core\_double\_buffer\_tb.v \&\& vvp double\_buffer\_sim
iverilog -g2012 -o checksum\_sim fletcher32.v mac\_cell.v mac\_array16.v scratchpad.v fsm.v tensor\_core.v tensor\_core\_checksum\_tb.v \&\& vvp checksum\_sim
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
* **FP16 multiplier** — replace integer `a\*b` with IEEE 754 half-precision:
exponent alignment, mantissa Wallace tree, normalize, round. Weeks of RTL.
* **Scale to 16×16×16** — outer tile loop in FSM, multiple C tiles.

## Principles

* Never copy matrix data. Tiles are pointer windows into original allocations.
* Validate every B strip on every access. No lazy caching of checksums.
Implemented at both layers: `sw/matmul_checked.c` validates B in software
(abort + free the whole result on any mismatch); `fletcher32.v`/`fsm.v` validate
*both* A and B in the RTL layer (drop the corrupt strip, keep computing, report
per-operand bitmasks of exactly which k's) — see "Known issues / next" above
for why the two differ.
* Accumulators never spill to memory mid-computation.
* Scratchpad bandwidth designed to exactly saturate MAC array input width.

