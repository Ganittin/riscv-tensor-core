"""cocotb fuzz tests. Started by run_fuzz.py, which picks one test per DUT and
passes the settings in FUZZ_* environment variables. One simulator process is
one shard: it runs its share of the vectors and writes the tally to a JSON file.
"""
import json
import os
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import Timer

import ref_model as ref
import stimulus as stim

SHARD = int(os.environ["FUZZ_SHARD"])
SHARDS = int(os.environ["FUZZ_SHARDS"])
SEED = int(os.environ["FUZZ_SEED"])
VECTORS = int(os.environ["FUZZ_VECTORS"])        # for this shard
MAX_EXAMPLES = 5


def drive(sig, arr):
    sig.value = int.from_bytes(arr.tobytes(), "little")


def drive_bits(sig, mask):
    drive(sig, np.packbits(mask, bitorder="little"))


def sample(sig):
    """Output bus -> uint32 per lane. An X or Z anywhere is an error."""
    bits = np.frombuffer(str(sig.value).encode(), np.uint8) - ord("0")
    assert bits.max() <= 1, f"X or Z on {sig._path}"
    return np.packbits(bits)[::-1].copy().view("<u4")


class Tally:
    def __init__(self, dut):
        self.log = dut._log
        self.vectors = self.mismatches = 0
        self.coverage, self.examples = {}, []

    def check(self, got, want, describe, coverage):
        self.vectors += len(want)
        for name, hit in coverage.items():
            self.coverage[name] = self.coverage.get(name, 0) + int(np.count_nonzero(hit))
        bad = np.flatnonzero(got != want)
        self.mismatches += len(bad)
        for i in bad[:MAX_EXAMPLES - len(self.examples)]:
            self.examples.append(f"{describe(i)}: got {got[i]:08x}, expected {want[i]:08x}")

    def finish(self):
        Path("tally.json").write_text(json.dumps({
            "vectors": self.vectors, "mismatches": self.mismatches,
            "coverage": self.coverage, "examples": self.examples}))
        for e in self.examples:
            self.log.error(e)
        assert self.mismatches == 0, f"{self.mismatches} of {self.vectors} vectors wrong"


def batches(r, lanes, corners, generate):
    """This shard's slice of the directed corners, then random up to VECTORS."""
    cols = [c[SHARD::SHARDS] for c in corners]
    short = max(VECTORS - len(cols[0]), 0)
    short += -(len(cols[0]) + short) % lanes                 # fill the last batch
    cols = [np.concatenate(p) for p in zip(cols, generate(r, short))]
    for i in range(0, len(cols[0]), lanes):
        yield [c[i:i + lanes] for c in cols]


def cross(values):
    a, b = np.meshgrid(values, values)
    return a.ravel(), b.ravel()


@cocotb.test()
async def fp16_mul(dut):
    r, t = np.random.default_rng([SEED, SHARD]), Tally(dut)
    lanes = len(dut.y) // 32
    for a, b in batches(r, lanes, cross(stim.corners16()), stim.fp16_pairs):
        drive(dut.a, a)
        drive(dut.b, b)
        await Timer(1, "ns")
        y = ref.fp16_mul(a, b)
        sub_a, sub_b = ref.is_sub16(a), ref.is_sub16(b)
        t.check(sample(dut.y), y, lambda i: f"{a[i]:04x} * {b[i]:04x}", {
            "subnormal x normal": (sub_a ^ sub_b) & ~ref.is_nan32(y) & ~ref.is_inf32(y) & ~ref.is_zero32(y),
            "subnormal x subnormal": sub_a & sub_b,
            "-0 result": y == 0x80000000,
            "inf result": ref.is_inf32(y),
            "0 x inf": (ref.is_zero16(a) & ref.is_inf16(b)) | (ref.is_inf16(a) & ref.is_zero16(b)),
            "NaN operand": ref.is_nan16(a) | ref.is_nan16(b),
            "|result| > fp16 max": ((y & 0x7FFFFFFF) > 0x477FE000) & ((y & 0x7FFFFFFF) < 0x7F800000),
        })
    t.finish()


@cocotb.test()
async def fp32_add(dut):
    r, t = np.random.default_rng([SEED, SHARD]), Tally(dut)
    lanes = len(dut.y) // 32
    for a, b in batches(r, lanes, cross(stim.corners32()), stim.fp32_pairs):
        drive(dut.a, a)
        drive(dut.b, b)
        await Timer(1, "ns")
        y = ref.fp32_add(a, b)
        finite = ((a & 0x7F800000) != 0x7F800000) & ((b & 0x7F800000) != 0x7F800000)
        with np.errstate(all="ignore"):
            # float64 holds the sum exactly unless the exponents are far apart;
            # close enough for counting how often each case was hit
            x, w = a.view("<f4").astype(float), b.view("<f4").astype(float)
            s, fy = x + w, y.view("<f4").astype(float)
            ulp = np.ldexp(1.0, np.maximum((y >> 23 & 0xFF).astype(int), 1) - 150)
            exact = (s - x == w) & (s - w == x)
            tie = finite & exact & (np.abs(s - fy) == ulp / 2)
        t.check(sample(dut.y), y, lambda i: f"{a[i]:08x} + {b[i]:08x}", {
            "subnormal operand": ref.is_sub32(a) | ref.is_sub32(b),
            "subnormal result": ref.is_sub32(y),
            "two subnormals -> normal": ref.is_sub32(a) & ref.is_sub32(b) & ((y & 0x7F800000) != 0),
            "overflow to inf": finite & ref.is_inf32(y),
            "result = +-fp32 max": (y & 0x7FFFFFFF) == 0x7F7FFFFF,
            "exact cancel -> +0": finite & (y == 0) & ~ref.is_zero32(a),
            "-0 result": y == 0x80000000,
            "rounding tie": tie,
            "inf + -inf": ref.is_inf32(a) & ref.is_inf32(b) & (a != b),
            "NaN operand": ref.is_nan32(a) | ref.is_nan32(b),
        })
    t.finish()


@cocotb.test()
async def acc_round(dut):
    r, t = np.random.default_rng([SEED, SHARD]), Tally(dut)
    lanes = len(dut.y) // 32
    for hi, lo in batches(r, lanes, stim.corners_fixed(), stim.fixed):
        slot = np.empty((lanes, 3), np.uint32)               # 96-bit slots
        slot[:, 0] = lo & 0xFFFFFFFF
        slot[:, 1] = (lo >> 32 | hi << 14) & 0xFFFFFFFF
        slot[:, 2] = (hi >> 18) & 0xFFFFFFFF
        drive(dut.v, slot)
        await Timer(1, "ns")
        y = ref.round_fixed(hi, lo)

        # bits below the 24-bit significand, recovered from the rounded result
        e = (y >> 23 & 0xFF).astype(np.int64) - 127 + ref.FRAC
        low = np.where(hi < 0, -lo, lo) & ref.LIMB_MASK
        dropped = np.clip(e - 23, 0, ref.LIMB)               # exact while it fits lo
        rem = low & ((np.int64(1) << dropped) - 1)
        t.check(sample(dut.y), y, lambda i: f"acc = {(int(hi[i]) << ref.LIMB) + int(lo[i])} * 2^-48", {
            "zero": y == 0,
            "negative": y >> 31 == 1,
            "exact (no rounding)": (e <= 23) & (y != 0),
            "rounding tie": (dropped > 0) & (e - 23 <= ref.LIMB) & (rem == (np.int64(1) << np.maximum(dropped, 1) - 1)),
            "significand all zeros": (y & 0x7FFFFF) == 0,
            "top bit of the accumulator": e >= 91,
        })
    t.finish()


async def mac_cycle(dut, model, a, b, clear, en):
    """One clock. Inputs change while clk is low, outputs are read after the edge."""
    dut.clk.value = 0
    drive(dut.a, a)
    drive(dut.b, b)
    drive_bits(dut.clear, clear)
    drive_bits(dut.en, en)
    await Timer(1, "ns")
    dut.clk.value = 1
    await Timer(1, "ns")
    model.step(a, b, clear, en)
    return sample(dut.y)


async def mac_reset(dut, lanes):
    dut.clk.value = 0
    dut.rst_n.value = 0
    for s in (dut.a, dut.b, dut.clear, dut.en):
        s.value = 0
    await Timer(1, "ns")
    dut.rst_n.value = 1
    return ref.Mac(lanes)


@cocotb.test()
async def mac_cell(dut):
    r, t = np.random.default_rng([SEED, SHARD]), Tally(dut)
    lanes = len(dut.y) // 32

    # Headroom: 4096 terms (the GUARD=12 limit) without a clear, shard 0 only.
    # Lanes 0/1 hold the largest product, +/-; 2/3 the same but for one
    # smallest subnormal product each, whose bit must survive under the big sum
    # until lanes 2/3 cancel back down to it; the rest are random.
    if SHARD == 0:
        model = await mac_reset(dut, lanes)
        for k in range(4096):
            a, b = stim.fp16(r, lanes, False), stim.fp16(r, lanes, False)
            a[:4], b[:4] = 0x7BFF, 0x7BFF
            a[1] = 0xFBFF
            if 2048 <= k < 4095:
                a[2:4] = 0xFBFF                              # cancels 1..2047
            if k in (0, 4095):
                a[2:4], b[2:4] = [0x0001, 0x8001], 0x0001
            if k == 4095:
                a[2:4] = 0                                   # leaves +-2^-48
            # 1..2047 add, 2048..4094 subtract: equal counts, 2047 each
            got = await mac_cycle(dut, model, a, b, np.zeros(lanes, bool), np.ones(lanes, bool))
            t.check(got, model.acc(), lambda i: f"headroom step {k} lane {i}", {
                "4096-term maximum sum": np.array([k == 4095] * 2)})
        want = ref.exact_to_fp32(ref.Fraction(1, 1 << 48))
        assert model.acc()[2:4].tolist() == [want, want | 1 << 31], "headroom stimulus is wrong"

    model = await mac_reset(dut, lanes)
    a = b = np.zeros(lanes, np.uint16)
    for step in range(-(-VECTORS // lanes)):
        undo = r.random(lanes) < 0.2                         # subtract the last product
        special = r.random(lanes) < 0.03
        inf = r.random(lanes) < 0.01                         # else NaNs hide inf
        new_a, new_b = stim.fp16(r, lanes, False), stim.fp16(r, lanes, False)
        new_a = np.where(special, stim.fp16(r, lanes), new_a)
        new_a = np.where(inf, (new_a & 0x8000) | 0x7C00, new_a)
        a = np.where(undo, a ^ 0x8000, new_a).astype(np.uint16)
        b = np.where(undo, b, new_b).astype(np.uint16)
        clear, en = r.random(lanes) < 1 / 48, r.random(lanes) < 0.9
        was, was_spec = model.acc(), model.spec
        got = await mac_cycle(dut, model, a, b, clear, en)
        y, on, p = model.acc(), en & ~clear, ref.fp16_mul(a, b)
        t.check(got, y, lambda i: f"step {step} lane {i} (a={a[i]:04x} b={b[i]:04x} clear={int(clear[i])} "
                                  f"en={int(en[i])}, acc was {was[i]:08x})", {
            "cancels to +0": on & (y == 0) & (was != 0),
            "subnormal operand": on & (ref.is_sub16(a) | ref.is_sub16(b)),
            "-0 product": on & (p == 0x80000000),
            "|sum| < 2^-24": on & (y != 0) & ((y & 0x7FFFFFFF) < 0x33800000),
            "acc is inf": ref.is_inf32(y),
            "inf + -inf": on & ref.is_inf32(was_spec) & ref.is_inf32(p) & (was_spec != p),
            "NaN held": on & ref.is_nan32(was_spec),
            "clear while inf/NaN": clear & (was_spec != 0),
            "clear and en together": clear & en,
            "en low holds": ~en & ~clear,
        })
    t.finish()
