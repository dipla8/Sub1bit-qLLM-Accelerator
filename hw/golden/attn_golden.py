"""G8 attention golden (L4 attn_head): decode attention of one KV head and its G query heads, bit-exact with the RTL.

Inputs for one query token (position t, T = t + 1 cached tokens):
  q_bits (G, HD) bf16   the query heads after q_norm, RoPE and the FWHT rotation (L2/L3)
  k (T, HD) KW-bit ints in [-QK, QK] (QK = 2^(KW-1) - 1), ks (T,) bf16 scale   the rotated, quantized K cache (L3)
  v (T, HD) VW-bit ints,                                  vs (T,) bf16 scale   the same for V
  KW = VW = 8 is the default: E8 (evaluate) showed that int4 K wrecks the attention output on Qwen3-1.7B.
Everything below is integer arithmetic; softmax runs in base 2, so exp() becomes a table and shifts:
  stage a  q -> int16 lanes qi * 2^eq per head (in_quant F16, s_pre = 1)
  score    P_j = qi . k_j (exact),  t_j = P_j * Mk_j * CM * 2^(eq + Ek_j - 19),  T_j = RNE(t_j * 2^F), clamped to TW
           CM = round(log2(e) / sqrt(HD) * 2^19), a 17-bit constant: the 1/sqrt(d) scaling and the change to base 2,
           so t_j is log2 of exp(s_j). (A bf16 constant folded into s_pre is 0.3% off and doubled the error.)
  split    c_j = ceil(T_j / 2^F),  f_j = c_j * 2^F - T_j in [0, 2^F)       2^(T_j / 2^F) = 2^c_j * 2^(-f_j / 2^F)
           e_j = E2[f_j] = round(2^(PB - f_j / 2^F)) in (2^(PB-1), 2^PB]     (a 2^F-entry table)
  online   (one pass, token by token; >> is floor; the running maxima are integers, so a rescale is a shift)
           denominator:  ml' = max(ml, c_j),          l   <- (l >> (ml' - ml)) + (e_j >> (ml' - c_j))
           numerator:    ma' = max(ma, c_j + Ev_j),   wv  = (e_j * Mv_j) >> (ma' - c_j - Ev_j)
                                                       acc <- (acc >> (ma' - ma)) + wv * v_j          (HD lanes)
           the V scale's exponent Ev_j joins the numerator's maximum, so acc never needs per-token alignment
  final    R = floor(2^(LW+16) / (l normalized to LW bits)) in (2^16, 2^17],  o = acc * R * 2^(ma - ml - bl - 16)
           -> bf16 (RNE; flush to zero below the normal range, saturate above), bl = bitlen(l)
Bounds (T <= TMAX = 2^15): |P| < 2^(22+KW), |X| = |P * Mk * CM| < 2^(47+KW), |acc| < QV * 2^24 * T < 2^(38+VW)
(ACCW = 40 + VW), l <= T * 2^16 <= 2^31 (LW 32).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lowrank_golden as G  # noqa: E402

HD = 128
F = 10
PB = 16
TW = 32
LW = 32
TMAX = 1 << 15
CM_SH = 19
CM = round(math.log2(math.e) / math.sqrt(HD) * 2 ** CM_SH)
ONE = 0x3F80
F16 = G.FORMATS["F16"]


def _f32_to_bf16_bits(f):
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _e2_exact(f):
    """round(2^(PB - f/2^F)) by exact integer comparison: E is the answer iff (2E-1)^N <= (2v)^N < (2E+1)^N, N = 2^F."""
    n = 1 << F
    est = int(round(2.0 ** (PB - f / n)))
    big = 1 << (n * (PB + 1) - f)
    for E in (est - 1, est, est + 1):
        if (2 * E - 1) ** n <= big < (2 * E + 1) ** n:
            return E
    raise AssertionError(f)


E2 = np.array([_e2_exact(f) for f in range(1 << F)], np.int64)


# ---------------------------------------------------------------- reference data path pieces (L3 stand-ins)
def hadamard(n=HD):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def kv_quant(x, bits=8):
    """Symmetric per token (last axis): scale = bf16(amax / QM), x_int = clip(rint(x / scale), -QM, QM)."""
    qm = 2 ** (bits - 1) - 1
    x = np.asarray(x, np.float32)
    sb = _f32_to_bf16_bits(np.abs(x).max(-1) / np.float32(qm))
    s = G.bf16_to_f32(sb)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.where(s[..., None] > 0, np.clip(np.rint(x / s[..., None]), -qm, qm), 0)
    return xi.astype(np.int64), sb


# ---------------------------------------------------------------- the unit
def quantize_q(q_bits):
    """(G, HD) bf16 -> qi (G, HD) int16 lanes, eq (G,): value = qi * 2^eq = q."""
    qi, _, _, ez = G.stage_a(q_bits, np.full(q_bits.shape[-1], ONE, np.uint16), F16)
    return qi, ez[..., 0]


def _bitlen(v):
    v = np.asarray(v, np.int64)
    return np.where(v > 0, G.bitlen(np.maximum(v, 0)), 0)


def scores(qi, eq, k, ks):
    """-> T (T, G) int64: base-2 logits in units of 2^-F, clamped to TW bits."""
    _, Mk, Ek = G.bf16_fields(ks)                       # scales are positive (sign bit ignored)
    P = k @ qi.T                                        # (T, G)
    X = P * (Mk * CM)[:, None]
    sh = Ek[:, None] + eq[None, :] + F - CM_SH
    mag = np.abs(X)
    lo, hi = -(1 << (TW - 1)), (1 << (TW - 1)) - 1
    over = (mag > 0) & (sh > 0) & (_bitlen(mag) + sh > TW - 1)
    m = np.where(sh > 0, np.left_shift(mag, np.where(over, 0, np.clip(sh, 0, 62))), G.rne_shift(mag, np.clip(-sh, 0, 62)))
    m = np.where(over, 1 << TW, m)
    T = np.where(X < 0, -m, m)
    return np.clip(T, lo, hi)


def split(T):
    f = (-T) & ((1 << F) - 1)
    c = (T + f) >> F
    return c, E2[f]


def online(c, e, vs, v):
    """One-pass softmax-weighted sum. c, e (T, G); vs (T,) bf16; v (T, HD). Returns acc (G, HD), l, ma, ml (G,)."""
    _, Mv, Ev = G.bf16_fields(vs)
    Tn, Gn = c.shape
    acc = np.zeros((Gn, v.shape[1]), np.int64)
    l = np.zeros(Gn, np.int64)
    ml = ma = None
    for j in range(Tn):
        cj = c[j]
        ca = cj + Ev[j]
        nml = cj if j == 0 else np.maximum(ml, cj)
        nma = ca if j == 0 else np.maximum(ma, ca)
        sl = np.zeros(Gn, np.int64) if j == 0 else nml - ml
        sa = np.zeros(Gn, np.int64) if j == 0 else nma - ma
        l = (l >> np.minimum(sl, 63)) + (e[j] >> np.minimum(nml - cj, 63))
        wv = (e[j] * Mv[j]) >> np.minimum(nma - ca, 63)
        acc = (acc >> np.minimum(sa, 63)[:, None]) + wv[:, None] * v[j][None, :]
        ml, ma = nml, nma
    return acc, l, ma, ml


def to_bf16_fs(Y, E):
    """bf16 bits of Y * 2^E (Python ints, any size), RNE; flush to +0 below the normal range, saturate to
    +-max finite above."""
    if Y == 0:
        return 0
    sign, mag = int(Y < 0), abs(Y)
    sh = mag.bit_length() - 8
    if sh <= 0:
        m = mag << -sh
    else:
        fl, rem, half = mag >> sh, mag & ((1 << sh) - 1), 1 << (sh - 1)
        m = fl + int(rem > half or (rem == half and fl & 1))
    carry = m >> 8
    m >>= carry
    ef = sh + carry + E + 134
    if ef <= 0:
        return 0
    if ef >= 255:
        return (sign << 15) | 0x7F7F
    return (sign << 15) | (ef << 7) | (m & 0x7F)


def recip(l):
    """R = floor(2^(LW+16) / ln), ln = l << (LW - bitlen(l)) in [2^(LW-1), 2^LW): R in (2^16, 2^17]."""
    l = int(l)
    return (1 << (LW + 16)) // (l << (LW - l.bit_length()))


def finalize(acc, l, ma, ml):
    out = np.zeros(acc.shape, np.uint16)
    for g in range(acc.shape[0]):
        R, E = recip(l[g]), int(ma[g]) - int(ml[g]) - int(l[g]).bit_length() - 16
        for i in range(acc.shape[1]):
            out[g, i] = to_bf16_fs(int(acc[g, i]) * R, E)
    return out


def attend(q_bits, k, ks, v, vs):
    """The whole unit for one query: (G, HD) bf16 out bits, plus the intermediates."""
    assert 1 <= k.shape[0] <= TMAX
    qi, eq = quantize_q(q_bits)
    T = scores(qi, eq, k, ks)
    c, e = split(T)
    acc, l, ma, ml = online(c, e, vs, v)
    return {"out": finalize(acc, l, ma, ml), "qi": qi, "eq": eq, "T": T, "c": c, "e": e, "acc": acc, "l": l,
            "ma": ma, "ml": ml}


# ---------------------------------------------------------------- real data: inputs and accuracy
def load_layer(big_dir, layer):
    d = np.load(Path(big_dir) / f"attn_L{layer}.npz")
    return {k: d[k] for k in ("q", "k", "v", "o")}


def head_case(d, t, kv, rot=True, KW=8, VW=8):
    """Unit inputs for query position t, KV head kv (query heads g*kv ..) of a layer dict from load_layer."""
    Hm = hadamard() if rot else np.eye(HD)
    g = d["q"].shape[1] // d["k"].shape[1]
    q = G.bf16_to_f32(d["q"][t, kv * g:(kv + 1) * g]) @ Hm.T
    k = G.bf16_to_f32(d["k"][:t + 1, kv]) @ Hm.T
    v = G.bf16_to_f32(d["v"][:t + 1, kv]) @ Hm.T
    ki, ks = kv_quant(k, KW)
    vi, vs = kv_quant(v, VW)
    return {"q_bits": _f32_to_bf16_bits(q.astype(np.float32)), "k": ki, "ks": ks, "v": vi, "vs": vs, "Hm": Hm, "g": g}


def _attn64(q, k, v):
    s = q @ k.T / math.sqrt(HD)
    p = np.exp(s - s.max(-1, keepdims=True))
    return (p / p.sum(-1, keepdims=True)) @ v


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def evaluate(big_dir, layers=(1, 3, 20), positions=(0, 7, 63, 200, 511), formats=((8, 8), (4, 4)), out=None):
    """Per (layer, position, KV head) and KV format (KW, VW): relative error of
         hw       the unit's output (un-rotated) vs exact fp64 attention on the model's bf16 q/k/v
         kv       exact fp64 attention on the dequantized KV (same rotation): the KV format's own error
         softmax  hw vs kv in the rotated basis: what the fixed-point online softmax + output rounding add
         model    the model's own bf16 attention output vs the same fp64 reference (the GPU's error)"""
    res = {}
    for L in layers:
        d = load_layer(big_dir, L)
        for KW, VW in formats:
            rows = []
            for t in positions:
                for kv in range(d["k"].shape[1]):
                    cs = head_case(d, t, kv, KW=KW, VW=VW)
                    g, Hm = cs["g"], cs["Hm"]
                    qf = G.bf16_to_f32(d["q"][t, kv * g:(kv + 1) * g]).astype(np.float64)
                    ref = _attn64(qf, G.bf16_to_f32(d["k"][:t + 1, kv]).astype(np.float64),
                                  G.bf16_to_f32(d["v"][:t + 1, kv]).astype(np.float64))
                    hwr = G.bf16_to_f32(attend(cs["q_bits"], cs["k"], cs["ks"], cs["v"], cs["vs"])["out"])
                    kvr = _attn64(G.bf16_to_f32(cs["q_bits"]).astype(np.float64),
                                  cs["k"] * G.bf16_to_f32(cs["ks"])[:, None], cs["v"] * G.bf16_to_f32(cs["vs"])[:, None])
                    rows.append({"hw": _rel(hwr @ Hm, ref), "kv": _rel(kvr @ Hm, ref), "softmax": _rel(hwr, kvr),
                                 "model": _rel(G.bf16_to_f32(d["o"][t, kv * g:(kv + 1) * g]), ref)})
            summ = {k: {"median": float(np.median([r[k] for r in rows])), "max": float(np.max([r[k] for r in rows]))}
                    for k in rows[0]}
            res[f"L{L}_k{KW}v{VW}"] = summ
            print(f"layer {L} k{KW}v{VW}: " + "  ".join(f"{k} {v['median']:.4f}/{v['max']:.4f}" for k, v in summ.items()))
    if out:
        Path(out).write_text(json.dumps({"positions": list(positions), "CM": CM, "F": F, "PB": PB, "note":
                                         "relative L2 error, median/max over positions x 8 KV heads (2 q heads each)",
                                         "results": res}, indent=1), encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    big = sys.argv[1] if len(sys.argv) > 1 else "/mnt/c/Users/konst/nq_runs/hw_data"
    evaluate(big, out=Path(__file__).resolve().parent / "data" / "qwen3-1.7b-nq-1.0" / "attn_eval.json")
