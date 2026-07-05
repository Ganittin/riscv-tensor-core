# riscv-tensor-core

RISC-V vector matmul → RTL tensor core, built from scratch, no shortcuts.

## Trajectory

```
RVV assembly (vfmacc.vf)
  → tiled GEMM (j-outer, accumulators never spill)
    → Fletcher-32 checksummed B-strip validation (every strip, every time)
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
|`scratchpad.v`|double-buffered dual-port SRAM — 2*K-deep banks (wr\_buf/rd\_buf select), DMA write port + registered MAC read port|
|`fsm.v`|control FSM — independent loader (LOAD into shadow bank) + compute (CLEAR→PRIME→COMPUTE→DRAIN→DONE) blocks, synced by a shadow\_valid/consume handshake|
|`tensor\_core.v`|top-level — FSM + scratchpad + mac\_array16 + output register|

## Testbenches

|file|tests|
|-|-|
|`mac\_cell\_tb.v`|accumulation, tile clear, en hold, async reset|
|`mac\_array16\_tb.v`|16×16 matmul, A*I=A, A*2I=2A, tile boundary|
|`scratchpad\_tb.v`|DMA fill all K slices, MAC read each slice, bandwidth|
|`fsm\_tb.v`|full state sequence, cycle-accurate trace|
|`tensor\_core\_tb.v`|integration: FSM + scratchpad + mac\_array16 + drain, driven through the real DMA interface end-to-end|
|`tensor\_core\_double\_buffer\_tb.v`|two tiles back-to-back via `load\_ready`: correctness of both results, measured done-to-done latency proving tile B's LOAD overlapped tile A's compute, and a negative case confirming a premature 3rd `start` is dropped|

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
iverilog -g2012 -o tensor\_core\_sim mac\_cell.v mac\_array16.v scratchpad.v fsm.v tensor\_core.v tensor\_core\_tb.v \&\& vvp tensor\_core\_sim
iverilog -g2012 -o double\_buffer\_sim mac\_cell.v mac\_array16.v scratchpad.v fsm.v tensor\_core.v tensor\_core\_double\_buffer\_tb.v \&\& vvp double\_buffer\_sim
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
* **FP16 multiplier** — replace integer `a\*b` with IEEE 754 half-precision:
exponent alignment, mantissa Wallace tree, normalize, round. Weeks of RTL.
* **Scale to 16×16×16** — outer tile loop in FSM, multiple C tiles.

## Principles

* Never copy matrix data. Tiles are pointer windows into original allocations.
* Validate every B strip on every access. No lazy caching of checksums.
* Accumulators never spill to memory mid-computation.
* Scratchpad bandwidth designed to exactly saturate MAC array input width.

