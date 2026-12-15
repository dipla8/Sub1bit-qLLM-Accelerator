"""G3: bit-exact golden model of one NanoQuant low-rank sign linear. Spec: FORMATS.md (G2).

    y = s_post ⊙ (U · (V · (s_pre ⊙ x)))      U, V ∈ {±1};  x, s_pre, s_post are bf16;  no s_mid (NanoQuant default)

Stages (FINAL PLAN step 2):
  a  p = s_pre ⊙ x (exact), shared power-of-two exponent, round to XW-bit integer lanes q   [rounding #1, RNE]
  b  z = V · q          (GEMV#1, exact integer adds)
  c  s_mid              (absent in NanoQuant default: ×1, nothing to do)
  d  y = U · z          (GEMV#2, exact integer adds)
  e  out = bf16(s_post ⊙ y · 2^e_z)                                                          [rounding #2, RNE]

Everything is integer arithmetic plus power-of-two exponent bookkeeping, so the RTL can match it bit for bit.
cocotb tests import this module (numpy only, no torch).

CLI: python hw/golden/lowrank_golden.py hw/golden/data/qwen3-1.7b-nq-1.0
     → error of each format on the exported real layers; writes golden_eval.json next to the data.
"""
import json
import os
import sys
from dataclasses import dataclass

import numpy as np

NEG = -10_000  # "log2 of zero" sentinel


@dataclass(frozen=True)
class Fmt:
    name: str
    xw: int         # signed lane width of the quantized input (bits)
    group: int = 0  # inputs that share one exponent; 0 = the whole vector
    dz: int = 0     # grouped formats only: group exponents are floored at (top exponent - dz)


FORMATS = {
    "F8": Fmt("F8", 8),                      # int8 lanes, one exponent per vector
    "F8X": Fmt("F8X", 8, group=32, dz=8),    # int8 lanes, one exponent per 32 inputs (MX-style), range-limited
    "F16": Fmt("F16", 16),                   # int16 lanes, one exponent per vector
}


# ---------------------------------------------------------------- integer helpers
def bitlen(v):
    """Bit length of non-negative integers (< 2^53): 0 -> 0, 1 -> 1, 255 -> 8."""
    v = np.asarray(v, np.int64)
    assert np.all(v >= 0) and np.all(v < 2**53)
    return np.frexp(v.astype(np.float64))[1].astype(np.int64)


def rne_shift(v, sh):
    """Round-to-nearest-even of v / 2^sh for integers v >= 0. sh <= 0 is an exact left shift."""
    v = np.asarray(v, np.int64)
    sh = np.broadcast_to(np.asarray(sh, np.int64), v.shape)
    left = np.left_shift(v, np.clip(-sh, 0, 62))
    s = np.clip(sh, 1, 62)
    fl = v >> s
    rem = v - (fl << s)
    half = np.left_shift(np.int64(1), s - 1)
    up = (rem > half) | ((rem == half) & ((fl & 1) == 1))
    return np.where(sh <= 0, left, fl + up)


def bf16_fields(bits):
    """bf16 bit patterns -> (sign 0/1, significand M incl. hidden bit (0..255), exponent E): value = (-1)^s * M * 2^E."""
    b = np.asarray(bits).astype(np.uint16).astype(np.int64)
    ef = (b >> 7) & 0xFF
    assert not np.any(ef == 0xFF), "inf/NaN in a bf16 input"
    f = b & 0x7F
    M = np.where(ef == 0, f, f | 0x80)
    E = np.where(ef == 0, 1, ef) - 127 - 7
    return (b >> 15) & 1, M, E


def bf16_to_f32(bits):
    return (np.asarray(bits).astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def to_bf16(sign, mag, E):
    """bf16 bit patterns of (-1)^sign * mag * 2^E, integer mag >= 0, single rounding (RNE). Zero -> +0."""
    mag = np.asarray(mag, np.int64)
    n = bitlen(mag)
    sh = n - 8                       # keep 8 significant bits (hidden bit + 7 fraction bits)
    m = rne_shift(mag, sh)
    carry = m >> 8                   # rounding overflowed to 256 -> 128 with exponent + 1
    m = m >> carry
    sh = sh + carry
    ef = sh + E + 7 + 127
    nz = mag > 0
    assert np.all((ef[nz] >= 1) & (ef[nz] <= 254)), "bf16 overflow/underflow (outside normal range)"
    bits = (np.asarray(sign, np.int64) << 15) | (ef << 7) | (m - 128)
    return np.where(nz, bits, 0).astype(np.uint16)


def signed_bits(maxabs):
    """Signed two's-complement width that holds every integer in [-maxabs, maxabs]."""
    return int(maxabs).bit_length() + 1


# ---------------------------------------------------------------- stages
def stage_a(x_bits, sp_bits, fmt):
    """Quantize p = s_pre * x to XW-bit lanes with shared power-of-two exponents.

    x_bits (..., IN) bf16 bits, sp_bits (IN,) bf16 bits.
    Returns q (lane integers, |q| <= 2^(XW-1)-1), e_el (exponent of each lane, value_i ≈ q_i * 2^e_el_i),
    qw = q << (e_el - e_z) (lanes aligned to the common exponent e_z), e_z (..., 1).
    """
    sx, Mx, Ex = bf16_fields(x_bits)
    ss, Ms, Es = bf16_fields(sp_bits)
    sign = sx ^ ss
    P = Mx * Ms                        # exact 16-bit product of the significands
    Ep = Ex + Es
    n = P.shape[-1]
    g = n if fmt.group == 0 else fmt.group
    assert n % g == 0
    lg = np.where(P > 0, bitlen(P) - 1 + Ep, NEG)          # floor(log2 |p_i|)
    lgg = lg.reshape(*lg.shape[:-1], n // g, g).max(-1)     # per group
    e_g = lgg - (fmt.xw - 2)          # max |p| / 2^e_g lies in [2^(XW-2), 2^(XW-1))
    e_top = e_g.max(-1, keepdims=True)
    e_g = np.maximum(e_g, e_top - fmt.dz)
    e_el = np.repeat(e_g, g, axis=-1)
    qmax = 2 ** (fmt.xw - 1) - 1
    qmag = np.minimum(rne_shift(P, e_el - Ep), qmax)        # saturate: only a value rounding up to 2^(XW-1)
    q = np.where(sign == 1, -qmag, qmag)
    e_z = e_top - fmt.dz
    qw = q << (e_el - e_z)
    return q, e_el, qw, e_z


def gemv_signs(a, S):
    """a (..., K) integers, S (N, K) ±1 -> a @ S.T exactly. float64 BLAS is exact while all sums < 2^53 (asserted)."""
    bound = np.abs(a).sum(-1).max() if a.size else 0
    assert bound < 2**53, "partial sums could exceed 2^53"
    return np.rint(a.astype(np.float64) @ S.T.astype(np.float64)).astype(np.int64)


def stage_e(y_int, e_z, so_bits):
    """out = bf16(s_post * y_int * 2^e_z): exact integer product with the 8-bit significand, one RNE rounding."""
    ss, Ms, Es = bf16_fields(so_bits)
    mag = np.abs(y_int) * Ms
    sign = (y_int < 0).astype(np.int64) ^ ss
    return to_bf16(sign, mag, e_z + Es)


def linear(x_bits, sp_bits, so_bits, V, U, fmt):
    """Whole linear. V (R, IN) ±1, U (OUT, R) ±1. Returns every intermediate (all exact integers)."""
    q, e_el, qw, e_z = stage_a(x_bits, sp_bits, fmt)
    z = gemv_signs(qw, V)
    y = gemv_signs(z, U)
    out = stage_e(y, e_z, so_bits)
    return {"q": q, "e_el": e_el, "qw": qw, "e_z": e_z, "z": z, "y": y, "out": out}


def widths(fmt, IN, R):
    """Worst-case signed widths: aligned lane, z (GEMV#1 result), y (GEMV#2 accumulator)."""
    lane = (2 ** (fmt.xw - 1) - 1) << fmt.dz
    return {"lane": signed_bits(lane), "z": signed_bits(IN * lane), "y": signed_bits(R * IN * lane)}


# ---------------------------------------------------------------- evaluation on real layers
def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _worst(a, b):
    return float((np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max())


def _f32_to_bf16_bits(f):
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def evaluate(data_dir):
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    res = {}
    print(f"{'layer':16s} {'what':22s} {'rel err':>9s} {'worst tok':>9s}  widths lane/z/y")
    for L in meta["layers"].values():
        d = np.load(os.path.join(data_dir, L["file"]))
        name = L["file"][:-4]
        y32 = d["y_fp32"].astype(np.float64)
        refs = {"GPU bf16 (PyTorch)": bf16_to_f32(d["y_torch_bf16bits"]),
                "bf16(fp32 math)": bf16_to_f32(_f32_to_bf16_bits(d["y_fp32"]))}
        res[name] = {}
        for k, v in refs.items():
            res[name][k] = {"rel": _rel(v, y32), "worst_token": _worst(v, y32)}
            print(f"{name:16s} {k:22s} {res[name][k]['rel']:9.2e} {res[name][k]['worst_token']:9.2e}")
        for fmt in FORMATS.values():
            r = linear(d["x_bf16bits"], d["s_pre_bf16bits"], d["s_post_bf16bits"], d["V"], d["U"], fmt)
            out = bf16_to_f32(r["out"]).astype(np.float64)
            w = widths(fmt, L["in"], L["rank"])
            used = {"z": signed_bits(np.abs(r["z"]).max()), "y": signed_bits(np.abs(r["y"]).max())}
            res[name][fmt.name] = {"rel": _rel(out, y32), "worst_token": _worst(out, y32),
                                   "widths_worst_case": w, "widths_used": used}
            print(f"{name:16s} {fmt.name:22s} {res[name][fmt.name]['rel']:9.2e} "
                  f"{res[name][fmt.name]['worst_token']:9.2e}  {w['lane']}/{w['z']}/{w['y']} (used z {used['z']}, y {used['y']})")
        print()
    json.dump(res, open(os.path.join(data_dir, "golden_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    evaluate(sys.argv[1])
