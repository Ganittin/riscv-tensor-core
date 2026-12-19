"""Expected results for the fuzz tests, vectorized with numpy.

The arithmetic comes from the CPU's own IEEE 754 hardware (through numpy), so
nothing here copies the RTL's bit manipulation. What the CPU does not define
the way this project does, NaN payloads, is written out explicitly.

self_test() checks these functions in turn against exact rational arithmetic
(fractions.Fraction + struct), so a wrong reference can't pass unnoticed.
"""
import random
import struct
from fractions import Fraction

import numpy as np

QNAN = np.uint32(0x7FC00000)     # what the RTL returns for an invalid operation
QUIET = np.uint32(0x00400000)
LIMB = 46                        # fixed-point values are hi * 2^46 + lo
LIMB_MASK = (1 << LIMB) - 1
FRAC = 48                        # accumulator LSB = 2^-48


# ── classify ──────────────────────────────────────────────────────────────────
def is_nan16(x): return (x & 0x7FFF) > 0x7C00
def is_inf16(x): return (x & 0x7FFF) == 0x7C00
def is_zero16(x): return (x & 0x7FFF) == 0
def is_sub16(x): return ((x & 0x7C00) == 0) & ~is_zero16(x)
def is_nan32(x): return (x & 0x7FFFFFFF) > 0x7F800000
def is_inf32(x): return (x & 0x7FFFFFFF) == 0x7F800000
def is_zero32(x): return (x & 0x7FFFFFFF) == 0
def is_sub32(x): return ((x & 0x7F800000) == 0) & ~is_zero32(x)


# ── fp16_mul ──────────────────────────────────────────────────────────────────
def fp16_mul(a, b):
    """a, b: uint16 bit patterns -> uint32 bit patterns."""
    with np.errstate(all="ignore"):
        y = (a.view(np.float16).astype(np.float32)
             * b.view(np.float16).astype(np.float32)).view(np.uint32)

    def widen_nan(x):
        # fp16_mul.v's convention: a new quiet bit, then all 10 fraction bits
        # below it. (An IEEE fp16->fp32 conversion would shift the payload one
        # bit higher, landing fp16's own quiet bit on fp32's: 7e00 -> 7fc00000.
        # Here 7e00 -> 7fe00000.)
        x = x.astype(np.uint32)
        return ((x & 0x8000) << 16) | 0x7F800000 | QUIET | ((x & 0x3FF) << 12)

    y = np.where(is_nan32(y), QNAN, y)           # 0 x inf
    y = np.where(is_nan16(b), widen_nan(b), y)
    return np.where(is_nan16(a), widen_nan(a), y).astype(np.uint32)


# ── fp32_add ──────────────────────────────────────────────────────────────────
def fp32_add(a, b):
    """a, b: uint32 bit patterns -> uint32 bit patterns."""
    with np.errstate(all="ignore"):
        y = (a.view(np.float32) + b.view(np.float32)).view(np.uint32)
    y = np.where(is_nan32(y), QNAN, y)           # inf + -inf
    y = np.where(is_nan32(b), b | QUIET, y)
    return np.where(is_nan32(a), a | QUIET, y).astype(np.uint32)


# ── wide fixed point ──────────────────────────────────────────────────────────
# 93 bits don't fit an int64, so a value is a pair of int64 limbs:
# value = hi * 2^46 + lo, with 0 <= lo < 2^46 and the sign carried by hi.
def normalize(hi, lo):
    return hi + (lo >> LIMB), lo & LIMB_MASK


def shift_left(m, s):
    """Nonnegative int64 m < 2^26, shifted left by s (0..66), as limbs."""
    in_lo = s < LIMB
    sl = np.where(in_lo, s, 0)
    # split m first so that nothing overflows 63 bits
    top = m >> np.minimum(LIMB - sl, 62)
    lo = (m & ((np.int64(1) << np.minimum(LIMB - sl, 62)) - 1)) << sl
    sh = np.where(in_lo, 0, s - LIMB)
    return np.where(in_lo, top, m << sh), np.where(in_lo, lo, 0)


def round_fixed(hi, lo):
    """Limbs in units of 2^-48 -> nearest fp32, ties to even, as uint32.

    hi and lo are each exact as float64, but their sum may not be. Going
    float64 -> float32 would then round twice, and can turn "just above a tie"
    into "tie". So the first step rounds to odd instead: TwoSum recovers the
    exact error of the float64 add, and if there was one the last bit is
    forced to 1, which keeps "not exactly a tie" visible to the second step.
    """
    x, y = hi.astype(np.float64) * 2.0 ** LIMB, lo.astype(np.float64)
    s = x + y
    t = s - x
    err = (x - (s - t)) + (y - t)
    even = (s.view(np.uint64) & np.uint64(1)) == 0
    s = np.where((err != 0) & even, np.nextafter(s, np.copysign(np.inf, err)), s)
    return (s * 2.0 ** -FRAC).astype(np.float32).view(np.uint32)


def product_fixed(a, b):
    """Finite fp16 pairs -> exact product as limbs (units of 2^-48)."""
    def decode(x):
        e, f = (x >> 10) & 31, x & 0x3FF
        return np.where(e == 0, f, f + 1024), np.maximum(e, 1)
    a, b = a.astype(np.int64), b.astype(np.int64)
    (ma, ea), (mb, eb) = decode(a), decode(b)
    hi, lo = shift_left(ma * mb, ea + eb - 2)
    neg = ((a ^ b) & 0x8000) != 0
    return normalize(np.where(neg, -hi, hi), np.where(neg, -lo, lo))


class Mac:
    """Cycle-accurate model of a row of mac_cells."""

    def __init__(self, lanes):
        self.hi = np.zeros(lanes, np.int64)
        self.lo = np.zeros(lanes, np.int64)
        self.spec = np.zeros(lanes, np.uint32)   # 0, or an inf/NaN pattern

    def step(self, a, b, clear, en):
        en = en & ~clear
        p = fp16_mul(a, b)
        p_nan, p_inf = is_nan32(p), is_inf32(p)
        hi, lo = product_fixed(a, b)
        add = en & ~p_nan & ~p_inf
        self.hi, self.lo = normalize(self.hi + np.where(add, hi, 0),
                                     self.lo + np.where(add, lo, 0))
        # first NaN sticks; opposite infinities are invalid; else inf sticks
        s = self.spec
        new = np.where(is_inf32(s) & p_inf & (s != p), QNAN,
                       np.where(p_nan | (p_inf & (s == 0)), p, s))
        s = np.where(en & ~is_nan32(s), new, s)
        self.spec = np.where(clear, 0, s).astype(np.uint32)
        self.hi = np.where(clear, 0, self.hi)
        self.lo = np.where(clear, 0, self.lo)

    def acc(self):
        return np.where(self.spec != 0, self.spec, round_fixed(self.hi, self.lo))


# ── reference for the reference ───────────────────────────────────────────────
def exact_to_fp32(v):
    """Fraction -> fp32 bits, nearest-even, by exact remainder vs one half."""
    if v == 0:
        return 0
    sign, v = (0x80000000, -v) if v < 0 else (0, v)
    e = v.numerator.bit_length() - v.denominator.bit_length()
    if v < Fraction(2) ** e:
        e -= 1
    e = max(e, -126)
    q = v / Fraction(2) ** (e - 23)              # in units of the last place
    n, rem = q.numerator // q.denominator, q % 1
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n & 1):
        n += 1
    # n carries its implicit 1, so adding it in (not ORing) handles
    # subnormals and a rounding carry into the exponent alike
    bits = ((e + 126) << 23) + n
    return sign | min(bits, 0x7F800000)


def self_test(n=4000, seed=1):
    r = random.Random(seed)

    def f16(h): return Fraction(struct.unpack("<e", struct.pack("<H", h))[0])
    def f32(w): return Fraction(struct.unpack("<f", struct.pack("<I", w))[0])

    def check(name, got, want, inputs):
        for g, w, i in zip(got.tolist(), want, inputs):
            if g != w:
                raise AssertionError(f"reference {name}{i}: {g:08x}, exact {w:08x}")

    # fp16 pairs: r.choice of a raw exponent keeps subnormals common
    def h(): return r.getrandbits(1) << 15 | r.choice([0, 0, 1, 15, 29, 30, r.randrange(31)]) << 10 | r.getrandbits(10)
    pairs = [(h(), h()) for _ in range(n)]
    a, b = (np.array(c, np.uint16) for c in zip(*pairs))
    want = [exact_to_fp32(f16(x) * f16(y)) | ((x ^ y) & 0x8000) << 16 for x, y in pairs]
    check("fp16_mul", fp16_mul(a, b), want, pairs)
    check("product_fixed", round_fixed(*product_fixed(a, b)),
          [w if w & 0x7FFFFFFF else 0 for w in want], pairs)

    # fp32 pairs with nearby exponents, so that rounding really happens
    pairs = []
    while len(pairs) < n:
        e = r.choice([0, 1, 2, 30, 127, 253, 254])
        g = min(254, max(0, e + r.randint(-27, 27)))
        fr = [r.choice([0, 1, 0x400000, 0x7FFFFF, r.getrandbits(23)]) for _ in "ab"]
        pairs.append((r.getrandbits(1) << 31 | e << 23 | fr[0],
                      r.getrandbits(1) << 31 | g << 23 | fr[1]))
    a, b = (np.array(c, np.uint32) for c in zip(*pairs))
    want = [exact_to_fp32(f32(x) + f32(y)) or (0x80000000 if x == y == 0x80000000 else 0)
            for x, y in pairs]
    check("fp32_add", fp32_add(a, b), want, pairs)

    # 93-bit values sitting on, or 1 LSB either side of, a rounding tie
    vals = []
    while len(vals) < n:
        k = r.randint(0, 66)
        v = ((1 << 23 | r.getrandbits(23)) << 2 | r.choice([0, 1, 2, 2, 2, 3])) << k
        vals.append((v + r.choice([-1, 0, 1])) * r.choice([-1, 1]))
    vals += [0, 1, -1, 2 ** 92 - 1, -2 ** 92]
    hi = np.array([v >> LIMB for v in vals], np.int64)
    lo = np.array([v & LIMB_MASK for v in vals], np.int64)
    check("round_fixed", round_fixed(hi, lo),
          [exact_to_fp32(Fraction(v, 1 << FRAC)) for v in vals], [(v,) for v in vals])


if __name__ == "__main__":
    self_test()
    print("reference model matches exact arithmetic")
