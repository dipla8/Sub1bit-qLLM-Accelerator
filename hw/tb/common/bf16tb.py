"""bf16 test helpers for the layer units (L1-L6): lane packing, random bf16 vectors with edge cases, real data."""
import numpy as np

from tbutil import BIG


def pack(vals, w=16):
    """Lane i of the int at bits [w*i, w*i + w) (two's complement for negative values)."""
    m = (1 << w) - 1
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & m) << (w * i)
    return out


def unpack(x, n, w=16, signed=False):
    m = (1 << w) - 1
    v = [(int(x) >> (w * i)) & m for i in range(n)]
    return [t - (1 << w) if signed and t >> (w - 1) else t for t in v] if signed else v


def rand_bf16(rng, n, emin=-20, emax=20, p_zero=0.02, p_sub=0.01):
    """n bf16 bit patterns: random sign and mantissa, exponent field 127 + U[emin, emax] (clipped to 1..254),
    a few +-0 and subnormals (which the units flush to zero)."""
    ef = np.clip(127 + rng.integers(emin, emax + 1, n), 1, 254)
    b = (rng.integers(0, 2, n) << 15) | (ef << 7) | rng.integers(0, 128, n)
    u = rng.random(n)
    b = np.where(u < p_zero, rng.integers(0, 2, n) << 15, b)
    b = np.where((u >= p_zero) & (u < p_zero + p_sub), (rng.integers(0, 2, n) << 15) | rng.integers(1, 128, n), b)
    return b.astype(np.uint16)


def layer_npz(L=0):
    return np.load(BIG / f"layer_L{L}.npz")


def model_global():
    return np.load(BIG / "model_global.npz")
