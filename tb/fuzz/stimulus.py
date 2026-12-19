"""Input generators aimed at where floating-point hardware breaks.

Uniform random bits almost never land on a rounding tie, a near-total
cancellation or the edge of overflow, so millions of them would mostly retest
the easy path. Each generator mixes strategies, and every vector picks one.
"""
import numpy as np

from ref_model import LIMB, LIMB_MASK, normalize, shift_left


def choose(r, n, *options):
    """Per element, take one of several length-n arrays at random."""
    return np.choose(r.integers(0, len(options), n), options)


def fractions(r, n, bits):
    """Mantissa fields: edges, single bits, runs of ones, and plain random."""
    full = (1 << bits) - 1
    edges = np.array([0, 1, 2, full, full - 1, 1 << (bits - 1),
                      (1 << (bits - 1)) - 1, (1 << (bits - 1)) + 1])
    k = r.integers(0, bits + 1, n)
    rnd = r.integers(0, full + 1, n)
    return choose(r, n, r.choice(edges, n), (1 << k) & full, (1 << k) - 1,
                  full ^ ((1 << k) - 1), rnd, rnd)


# ── fp16 ──────────────────────────────────────────────────────────────────────
def corners16():
    """Every fp16 exponent x edge mantissas x both signs."""
    f = np.array([0, 1, 2, 0x155, 0x1FF, 0x200, 0x201, 0x3FE, 0x3FF])
    return (np.array([0, 1])[:, None, None] << 15
            | np.arange(32)[:, None] << 10 | f).ravel().astype(np.uint16)


def fp16(r, n, specials=True):
    top = 32 if specials else 31
    edge_exp = r.choice([0, 0, 1, 2, 14, 15, 16, 29, 30, top - 1], n)
    exp = choose(r, n, edge_exp, r.integers(0, top, n))
    x = r.integers(0, 2, n) << 15 | exp << 10 | fractions(r, n, 10)
    return np.where(r.random(n) < 0.03, x & 0x8000, x).astype(np.uint16)   # +-0


def fp16_pairs(r, n):
    return fp16(r, n), fp16(r, n)


# ── fp32 ──────────────────────────────────────────────────────────────────────
def corners32():
    """fp32 boundary exponents (0, 1, around 1.0, max, inf/NaN) x edge mantissas."""
    e = np.array([0, 1, 2, 23, 24, 25, 126, 127, 128, 150, 151, 152, 253, 254, 255])
    f = np.array([0, 1, 2, 0x2AAAAA, 0x3FFFFF, 0x400000, 0x400001, 0x7FFFFE, 0x7FFFFF])
    return (np.array([0, 1])[:, None, None] << 31
            | e[:, None] << 23 | f).ravel().astype(np.uint32)


def fp32_pairs(r, n):
    def sign(): return r.integers(0, 2, n) << 31
    def frac(): return fractions(r, n, 23)
    base = choose(r, n, r.integers(0, 255, n), r.choice([0, 1, 2, 24, 25, 127, 253, 254], n))
    fa = frac()
    a = sign() | base << 23 | fa

    # exponents close enough that the operands overlap: rounding happens
    gap = np.clip(base + r.integers(-28, 29, n), 0, 254)
    near = sign() | gap << 23 | frac()
    # b = -a, give or take a few ULPs: near-total cancellation
    mag = np.clip((a & 0x7FFFFFFF) + r.integers(-4, 5, n), 0, 0x7F7FFFFF)
    cancel = (a ^ 0x80000000) & 0x80000000 | mag
    # |b| = half an ULP of a, exactly or one step either side: rounding ties
    half = (np.maximum(base, 25) - 24) << 23
    tie = sign() | (half + r.integers(-1, 2, n))
    # same sign, top exponents: overflow, including by rounding alone
    top = (a & 0x80000000) | r.choice([229, 230, 231, 252, 253, 254], n) << 23 | frac()
    a_top = (a & 0x80000000) | r.choice([253, 254, 254], n) << 23 | fa
    # both operands at or just above the subnormal range
    tiny = sign() | r.integers(0, 3, n) << 23 | frac()
    a_tiny = sign() | r.integers(0, 3, n) << 23 | fa
    # zeros, infinities, NaNs against anything
    special = sign() | choose(r, n, np.zeros(n, np.int64), np.full(n, 0x7F800000),
                              0x7F800000 | frac())
    wild = r.integers(0, 1 << 32, n)

    k = r.integers(0, 8, n)
    a = np.choose(k, [a, a, a, a_top, a_tiny, a, special, r.integers(0, 1 << 32, n)])
    b = np.choose(k, [near, cancel, tie, top, tiny, special, special[::-1], wild])
    swap = r.integers(0, 2, n) == 1
    return (np.where(swap, b, a).astype(np.uint32), np.where(swap, a, b).astype(np.uint32))


# ── 93-bit accumulator values, as limbs ───────────────────────────────────────
def fixed(r, n):
    # 24-bit significand + guard + sticky, anywhere in the word, +-1 LSB:
    # {guard, sticky} = 10 with no nudge is an exact tie
    m = (1 << 23 | fractions(r, n, 23)) << 2 | r.choice([0, 1, 2, 2, 2, 3], n)
    hi, lo = shift_left(m, r.integers(0, 67, n))
    edge = normalize(hi, lo + r.integers(-1, 2, n))
    # random value of random width, down to a single LSB
    w = r.integers(1, 93, n)
    hi = r.integers(0, 1 << 46, n) >> np.minimum(92 - w, 46)
    lo = r.integers(0, 1 << LIMB, n) >> np.maximum(46 - w, 0)
    pick = r.random(n) < 0.7
    hi, lo = np.where(pick, edge[0], hi), np.where(pick, edge[1], lo)
    neg = r.integers(0, 2, n) == 1
    return normalize(np.where(neg, -hi, hi), np.where(neg, -lo, lo))


def corners_fixed():
    """0, +-2^k and +-(2^k +- 1) for every bit position, and both extremes."""
    v = {0, 2 ** 92 - 1, -2 ** 92}
    for k in range(92):
        v |= {s * ((1 << k) + d) for s in (1, -1) for d in (-1, 0, 1)}
    v = sorted(v)
    return (np.array([x >> LIMB for x in v], np.int64),
            np.array([x & LIMB_MASK for x in v], np.int64))
