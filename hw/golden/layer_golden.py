"""G6: bit-exact golden model of one Qwen3 decoder layer as the RTL computes it (decode: one token at a time).

    x1 = rmsnorm(h, w_in)                                   L1
    q, k, v = linear(x1)                                    U4 (lowrank_golden.linear, F16 or F8X)
    q heads: rmsnorm(q_norm) -> rope -> FWHT -> bf16 * 2^-7 L1, L2, L3   (the 2^-7 undoes the unnormalized FWHT)
    k heads: rmsnorm(k_norm) -> rope -> FWHT -> int8 + scale L1, L2, L3   (appended to the KV cache)
    v heads:                            FWHT -> int8 + scale L3
    o head = FWHT(attn_head(q, K, V)) * 2^-7               L4 (attn_golden.attend), L3
    h = skip_add(h, linear_o(o))                            L5
    x2 = rmsnorm(h, w_post);  m = silu_mul(linear_gate(x2), linear_up(x2))    L1, L5
    h = skip_add(h, linear_down(m))                         L5

Number rules (all integer, so the RTL matches bit for bit):
  * bf16 inputs of the new units are decoded as (-1)^s * M * 2^E; subnormal inputs are flushed to zero (FTZ).
  * Every output is rounded once, RNE, to bf16; below the normal range it flushes to +0, above it saturates
    to +-max finite (round_bf16; the same rule as attn_golden.to_bf16_fs). An exact zero gives +0.
  * rmsnorm: S = sum floor(M^2 * 2^(FRN - 2(Emax - E))) (exact up to 2^-16 of the largest square), mean via the
    constant KN = 2^(32 + ceil log2 N) / N (exact for N = 2^k), + eps aligned by a floor shift, normalized to 32 bits,
    r = isqrt(2^80 // m) (25 bits), out = x * w * r: one rounding (PyTorch rounds twice).
  * rope: out = x * cos -+ x' * sin with both products exact (8x8 bits) and their sum rounded once. The sum keeps
    W = 20 bits below the larger product; anything shifted further only sets a sticky bit, which gives the same
    rounding as the exact sum (checked against Fractions in test_golden.py).
  * FWHT: the head (128 bf16) -> int16 lanes with one exponent (stage a, F16, s_pre = 1) -> 7 butterfly levels of
    the unnormalized Sylvester-Hadamard matrix (exact, 23 bits). H_u H_u = 128 I, so q and o carry a 2^-7, k and v
    none: (H_u q / 128) . (H_u k) = q . k and H_u (sum p H_u v) / 128 = sum p v.
  * KV quantizer: A = max |y|, 15-bit normalized A15, Mk = ceil(A15 / 127) (an 8-bit significand, renormalized if
    it reaches 256), step D = Mk * 2^sk, k = sat127((|y| * RK + 2^(23+sk)) >> (24+sk)) with RK = ceil(2^24 / Mk),
    scale = bf16(Mk * 2^(sk + e)). A power-of-two scale was measured worse (max error 11% -> 17% on layer 3).
  * silu_mul: sigma(|g|) from a 1025-entry table T[k] = round(sigma(k/64) * 2^24) with linear interpolation on 6
    fraction bits, sigma(-g) = 1 - sigma(g), 1 for |g| >= 16; out = g * sigma * up, one rounding.
  * skip_add: the exact sum of two bf16, rounded once (the same sticky argument as rope).

CLI (WSL, hw venv):  python3 hw/golden/layer_golden.py [big_dir]
  -> per real layer (layer_L*.npz from export_layer.py): error of this model (F16, F8X) and of the GPU's bf16 layer
     against float64 math of the same quantized weights, per token; writes data/.../layer_eval.json.
"""
import json
import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn_golden as A  # noqa: E402
import lowrank_golden as G  # noqa: E402

H, NH, NKV, HD, I = 2048, 16, 8, 128, 6144
GQ = NH // NKV
LINS = ("q", "k", "v", "o", "gate", "up", "down")
ONE = 0x3F80
FRN = 16            # rmsnorm: fraction bits of the aligned squares
RP = 40             # rmsnorm: r = isqrt(2^(2 RP) // m)
SW = 20             # rope / skip_add: bits kept below the larger operand before the sticky
SGB = 24            # silu: sigma in units of 2^-24
SGF = 6             # silu: interpolation fraction bits (table step 2^-6)
EPS = 1e-6


# ---------------------------------------------------------------- shared number helpers
def fields_ftz(bits):
    """bf16 bits -> (sign, M, E) with value (-1)^s M 2^E; subnormals (exponent field 0) flushed to zero (M = 0)."""
    b = np.asarray(bits).astype(np.uint16).astype(np.int64)
    ef = (b >> 7) & 0xFF
    assert not np.any(ef == 0xFF), "inf/NaN input"
    M = np.where(ef == 0, 0, (b & 0x7F) | 0x80)
    return (b >> 15) & 1, M, ef - 134


def round_bf16(sign, mag, E):
    """bf16 bits of (-1)^sign * mag * 2^E (numpy, mag < 2^53), one RNE; 0 -> +0; below the normal range -> +0,
    above it -> +-max finite. Same rule as attn_golden.to_bf16_fs."""
    mag = np.asarray(mag, np.int64)
    sign = np.broadcast_to(np.asarray(sign, np.int64), mag.shape)
    E = np.broadcast_to(np.asarray(E, np.int64), mag.shape)
    n = G.bitlen(mag)
    sh = n - 8
    m = G.rne_shift(mag, sh)
    carry = m >> 8
    m = m >> carry
    ef = sh + carry + E + 134
    bits = np.where(ef <= 0, 0, np.where(ef >= 255, (sign << 15) | 0x7F7F, (sign << 15) | (np.clip(ef, 0, 255) << 7) | (m & 0x7F)))
    return np.where(mag > 0, bits, 0).astype(np.uint16)


def f32_to_bf16(f):
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def sum2(s1, P1, E1, s2, P2, E2):
    """bf16 bits of (-1)^s1 P1 2^E1 + (-1)^s2 P2 2^E2 (P >= 0 integers < 2^16), rounded once. The smaller-exponent
    operand is shifted to SW bits below the larger one; bits shifted out further only set a sticky LSB."""
    s1, P1, E1, s2, P2, E2 = np.broadcast_arrays(*(np.asarray(a, np.int64) for a in (s1, P1, E1, s2, P2, E2)))
    swap = (P1 == 0) | ((P2 != 0) & (E2 > E1))
    sh_, Ph, Eh = np.where(swap, s2, s1), np.where(swap, P2, P1), np.where(swap, E2, E1)
    sl, Pl, El = np.where(swap, s1, s2), np.where(swap, P1, P2), np.where(swap, E1, E2)
    d = np.where(Pl == 0, 0, Eh - El)
    a = Ph << SW
    exact = d <= SW
    b_ex = Pl << np.clip(SW - d, 0, SW)
    k = np.clip(d - SW, 0, 40)
    b_fl = Pl >> k
    sticky = (Pl & ((np.int64(1) << k) - 1)) != 0
    b = np.where(exact, b_ex, b_fl | sticky.astype(np.int64))
    res = np.where(sh_ == 1, -a, a) + np.where(sl == 1, -b, b)
    return round_bf16((res < 0).astype(np.int64), np.abs(res), Eh - SW)


# ---------------------------------------------------------------- L1 rmsnorm
def _eps_parts(eps):
    m, e = math.frexp(float(np.float32(eps)))
    return int(m * 2 ** 24), e - 24          # float32 eps = EPS_M * 2^EPS_E exactly


EPS_M, EPS_E = _eps_parts(EPS)


def norm_consts(N):
    """(LGN, KN): mean = S * KN * 2^-(32 + LGN), KN = round(2^(32 + LGN) / N) (= 2^32 when N is a power of two)."""
    lgn = (N - 1).bit_length()
    return lgn, ((1 << (33 + lgn)) // N + 1) // 2


def rms_scale(S, Emax, N):
    """r, ev2 with 1 / sqrt(mean of squares + eps) ~ r * 2^(-RP - ev2). S = the aligned sum of squares (int)."""
    lgn, kn = norm_consts(N)
    tm = S * kn
    et = 2 * Emax - FRN - 32 - lgn
    if et >= EPS_E:
        v, ev = tm + (EPS_M >> (et - EPS_E)), et
    else:
        v, ev = (tm >> (EPS_E - et)) + EPS_M, EPS_E
    n = v.bit_length()
    mv, ev = (v >> (n - 32), ev + n - 32) if n > 32 else (v << (32 - n), ev - (32 - n))
    if ev & 1:
        mv, ev = mv << 1, ev - 1
    return math.isqrt((1 << (2 * RP)) // mv), ev // 2


def rmsnorm_parts(x_bits):
    """Per row of x (..., N): (S, Emax) as rms_scale wants them, Emax = None for an all-zero row."""
    s, M, E = fields_ftz(x_bits)
    rows = M.reshape(-1, M.shape[-1]), E.reshape(-1, E.shape[-1])
    out = []
    for Mr, Er in zip(*rows):
        nz = Mr > 0
        if not nz.any():
            out.append((0, None))
            continue
        Emax = int(Er[nz].max())
        d = np.minimum(2 * (Emax - Er), 40)
        out.append((int(np.where(nz, ((Mr * Mr) << FRN) >> d, 0).sum()), Emax))
    return out


def rmsnorm(x_bits, w_bits):
    x_bits = np.asarray(x_bits)
    N = x_bits.shape[-1]
    s, M, E = fields_ftz(x_bits)
    sw, Mw, Ew = fields_ftz(w_bits)
    rs, evs = [], []
    for S, Emax in rmsnorm_parts(x_bits):
        r, ev2 = (0, 0) if Emax is None else rms_scale(S, Emax, N)
        rs.append(r)
        evs.append(ev2)
    r = np.array(rs, np.int64).reshape(*x_bits.shape[:-1], 1)
    ev2 = np.array(evs, np.int64).reshape(*x_bits.shape[:-1], 1)
    return round_bf16(s ^ sw, M * Mw * r, E + Ew - RP - ev2)


# ---------------------------------------------------------------- L2 rope
def rope_row(inv_freq, pos):
    """cos, sin (64,) bf16 bits for one position: angle = float32(pos * inv_freq) as in the model, then cos/sin."""
    f = (np.float32(pos) * np.asarray(inv_freq, np.float32)).astype(np.float64)
    return f32_to_bf16(np.cos(f).astype(np.float32)), f32_to_bf16(np.sin(f).astype(np.float32))


def rope(x_bits, cos_bits, sin_bits):
    """x (..., 128): out[i] = x[i] c[i] - x[i+64] s[i], out[i+64] = x[i+64] c[i] + x[i] s[i] (the model's rotate_half)."""
    s, M, E = fields_ftz(x_bits)
    sc, Mc, Ec = fields_ftz(cos_bits)
    ss, Ms, Es = fields_ftz(sin_bits)
    h = HD // 2
    lo = (s[..., :h], M[..., :h], E[..., :h])
    hi = (s[..., h:], M[..., h:], E[..., h:])
    o_lo = sum2(lo[0] ^ sc, lo[1] * Mc, lo[2] + Ec, hi[0] ^ ss ^ 1, hi[1] * Ms, hi[2] + Es)
    o_hi = sum2(hi[0] ^ sc, hi[1] * Mc, hi[2] + Ec, lo[0] ^ ss, lo[1] * Ms, lo[2] + Es)
    return np.concatenate([o_lo, o_hi], -1)


# ---------------------------------------------------------------- L3 FWHT + KV quantizer
def fwht_int(x_bits):
    """x (..., 128) bf16 -> y (..., 128) = H_u . qi exactly, e (...): x ~ qi * 2^e (stage a, F16, s_pre = 1)."""
    qi, _, _, ez = G.stage_a(np.asarray(x_bits), np.full(HD, ONE, np.uint16), G.FORMATS["F16"])
    y = qi.astype(np.int64)
    h = 1
    while h < HD:
        y = y.reshape(*y.shape[:-1], HD // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = np.stack([a + b, a - b], -2).reshape(*y.shape[:-3], HD)
        h *= 2
    return y, ez[..., 0]


def fwht_bf16(x_bits, sh=-7):
    y, e = fwht_int(x_bits)
    return round_bf16((y < 0).astype(np.int64), np.abs(y), e[..., None] + sh)


def kv_scale(A_, e):
    """(Mk, sk, ks_bits) of the step D = Mk * 2^sk for amax A_ (int > 0) and the vector exponent e."""
    n = A_.bit_length()
    sk = n - 15
    a15 = A_ >> sk if sk >= 0 else A_ << -sk
    mq = (a15 + 126) // 127
    mk = mq if mq < 256 else (mq + 1) >> 1
    sk = sk if mq < 256 else sk + 1
    ef = sk + e + 134
    assert 1 <= ef <= 254, "KV scale outside the bf16 normal range"
    return mk, sk, (ef << 7) | (mk - 128)


def kv_quant_int(y, e):
    """y (..., 128) FWHT ints, e (...) -> k (..., 128) int8 values in [-127, 127], ks (...) bf16 bits (positive)."""
    y = np.asarray(y, np.int64)
    e = np.broadcast_to(np.asarray(e, np.int64), y.shape[:-1])
    yf, ef = y.reshape(-1, HD), e.reshape(-1)
    k = np.zeros_like(yf)
    ks = np.zeros(len(yf), np.uint16)
    for r in range(len(yf)):
        a_ = int(np.abs(yf[r]).max())
        if a_ == 0:
            continue
        mk, sk, ks[r] = kv_scale(a_, int(ef[r]))
        rk = ((1 << 24) + mk - 1) // mk
        mag = np.minimum(127, (np.abs(yf[r]) * rk + (1 << (23 + sk))) >> (24 + sk))
        k[r] = np.where(yf[r] < 0, -mag, mag)
    return k.reshape(y.shape), ks.reshape(y.shape[:-1])


def kv_quant(x_bits):
    return kv_quant_int(*fwht_int(x_bits))


# ---------------------------------------------------------------- L5 silu_mul, skip_add
def _sigma_table():
    getcontext().prec = 50
    out = []
    for k in range((16 << SGF) + 1):
        sg = 1 / (1 + (-Decimal(k) / (1 << SGF)).exp())
        out.append(int((sg * (1 << SGB) + Decimal("0.5")).to_integral_value(rounding="ROUND_FLOOR")))
    return np.array(out, np.int64)


SIG_T = _sigma_table()


def sigma_pos(X):
    """sigma(|g|) * 2^24 for X = floor(|g| * 2^(SGF + 6)) (int array); 2^24 for |g| >= 16 (X >= 2^16)."""
    X = np.asarray(X, np.int64)
    big = X >= (1 << 16)
    Xc = np.where(big, 0, X)
    idx, fr = Xc >> SGF, Xc & ((1 << SGF) - 1)
    t0, t1 = SIG_T[idx], SIG_T[np.minimum(idx + 1, len(SIG_T) - 1)]
    return np.where(big, 1 << SGB, t0 + (((t1 - t0) * fr) >> SGF))


def silu_mul(g_bits, u_bits):
    sg, Mg, Eg = fields_ftz(g_bits)
    su, Mu, Eu = fields_ftz(u_bits)
    sh = Eg + 2 * SGF
    X = np.where(sh >= 9, 1 << 16, np.where(sh >= 0, Mg << np.clip(sh, 0, 8), Mg >> np.clip(-sh, 0, 16)))
    sp = sigma_pos(X)
    sig = np.where(sg == 0, sp, (1 << SGB) - sp)
    return round_bf16(sg ^ su, Mg * sig * Mu, Eg + Eu - SGB)


def skip_add(a_bits, b_bits):
    sa, Ma, Ea = fields_ftz(a_bits)
    sb, Mb, Eb = fields_ftz(b_bits)
    return sum2(sa, Ma, Ea, sb, Mb, Eb)


# ---------------------------------------------------------------- layer
def unpack_layer(npz):
    """layer_L*.npz (export_layer.py) -> dict: per linear V (R, IN), U (OUT, R) as +-1 int8, sp, so; the norms."""
    d = np.load(npz)
    W = {}
    for n in LINS:
        IN, OUT, R = (int(v) for v in d[n + "_shape"])
        V = 1 - 2 * np.unpackbits(d[n + "_V"], axis=1, count=IN, bitorder="little").astype(np.int8)
        U = 1 - 2 * np.unpackbits(d[n + "_U"], axis=1, count=R, bitorder="little").astype(np.int8)
        W[n] = {"V": V, "U": U, "sp": d[n + "_sp"], "so": d[n + "_so"], "IN": IN, "OUT": OUT, "R": R}
    for k in ("w_in", "w_post", "q_norm", "k_norm"):
        W[k] = d[k]
    for k in ("h_in", "h_out", "o_in", "m_in"):
        if k in d:
            W[k] = d[k]
    return W


def lin(x_bits, Wl, fmt):
    return G.linear(np.asarray(x_bits)[None], Wl["sp"], Wl["so"], Wl["V"], Wl["U"], fmt)["out"][0]


def new_cache():
    return {"k": [np.zeros((0, HD), np.int64) for _ in range(NKV)], "ks": [np.zeros(0, np.uint16) for _ in range(NKV)],
            "v": [np.zeros((0, HD), np.int64) for _ in range(NKV)], "vs": [np.zeros(0, np.uint16) for _ in range(NKV)]}


def decoder_layer(h_bits, W, cache, cs, sn, fmt):
    """One token through one layer. cache (new_cache()) gets this token's K/V appended. Returns (h_out, inter)."""
    x1 = rmsnorm(h_bits, W["w_in"])
    q = lin(x1, W["q"], fmt)
    k = lin(x1, W["k"], fmt)
    v = lin(x1, W["v"], fmt)
    qn = rmsnorm(q.reshape(NH, HD), W["q_norm"])
    qp = rope(qn, cs, sn)
    qr = fwht_bf16(qp)
    kn = rmsnorm(k.reshape(NKV, HD), W["k_norm"])
    kp = rope(kn, cs, sn)
    kq, ks = kv_quant(kp)
    vq, vs = kv_quant(v.reshape(NKV, HD))
    orot = np.zeros((NH, HD), np.uint16)
    for kv in range(NKV):
        for name, val in (("k", kq[kv][None]), ("ks", ks[kv:kv + 1]), ("v", vq[kv][None]), ("vs", vs[kv:kv + 1])):
            cache[name][kv] = np.concatenate([cache[name][kv], val])
        r = A.attend(qr[kv * GQ:(kv + 1) * GQ], cache["k"][kv], cache["ks"][kv], cache["v"][kv], cache["vs"][kv])
        orot[kv * GQ:(kv + 1) * GQ] = r["out"]
    o = fwht_bf16(orot).reshape(H)
    a = lin(o, W["o"], fmt)
    h1 = skip_add(h_bits, a)
    x2 = rmsnorm(h1, W["w_post"])
    g = lin(x2, W["gate"], fmt)
    u = lin(x2, W["up"], fmt)
    m = silu_mul(g, u)
    dn = lin(m, W["down"], fmt)
    h2 = skip_add(h1, dn)
    inter = {"x1": x1, "q": q, "k": k, "v": v, "qn": qn, "qp": qp, "qr": qr, "kn": kn, "kp": kp, "kq": kq, "ks": ks,
             "vq": vq, "vs": vs, "orot": orot, "o": o, "a": a, "h1": h1, "x2": x2, "g": g, "u": u, "m": m, "dn": dn}
    return h2, inter


# ---------------------------------------------------------------- float64 reference of the same quantized layer
def layer_ref64(h, W, inv_freq):
    """h (T, H) float64 -> (T, H): exact math on the NanoQuant weights (no rounding, fp64 softmax, exact cos/sin)."""
    T = h.shape[0]
    f = lambda b: G.bf16_to_f32(b).astype(np.float64)  # noqa: E731

    def norm(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * f(w)

    def linf(x, Wl):
        return (((x * f(Wl["sp"])) @ Wl["V"].T.astype(np.float64)) @ Wl["U"].T.astype(np.float64)) * f(Wl["so"])

    ang = np.arange(T)[:, None].astype(np.float32) * np.asarray(inv_freq, np.float32)[None]
    c, s = np.cos(ang.astype(np.float64)), np.sin(ang.astype(np.float64))

    def rot(x):  # (T, heads, 128)
        a, b = x[..., :HD // 2], x[..., HD // 2:]
        return np.concatenate([a * c[:, None] - b * s[:, None], b * c[:, None] + a * s[:, None]], -1)

    x1 = norm(h, W["w_in"])
    q = rot(norm(linf(x1, W["q"]).reshape(T, NH, HD), W["q_norm"]))
    k = rot(norm(linf(x1, W["k"]).reshape(T, NKV, HD), W["k_norm"]))
    v = linf(x1, W["v"]).reshape(T, NKV, HD)
    o = np.zeros((T, NH, HD))
    mask = np.triu(np.ones((T, T), bool), 1)
    for hh in range(NH):
        sc = q[:, hh] @ k[:, hh // GQ].T / math.sqrt(HD)
        sc[mask] = -np.inf
        p = np.exp(sc - sc.max(-1, keepdims=True))
        o[:, hh] = (p / p.sum(-1, keepdims=True)) @ v[:, hh // GQ]
    h1 = h + linf(o.reshape(T, H), W["o"])
    x2 = norm(h1, W["w_post"])
    g = linf(x2, W["gate"])
    m = g / (1 + np.exp(-g)) * linf(x2, W["up"])
    return h1 + linf(m, W["down"])


def run_layer(W, T, fmt, inv_freq):
    """The golden layer over tokens 0..T-1 of the exported inputs (KV cache built as it goes)."""
    cache = new_cache()
    out = np.zeros((T, H), np.uint16)
    for t in range(T):
        cs, sn = rope_row(inv_freq, t)
        out[t], _ = decoder_layer(W["h_in"][t], W, cache, cs, sn, fmt)
    return out


def evaluate(big_dir, layers=(0, 1, 3), T=128, out=None):
    big = Path(big_dir)
    glob = np.load(big / "model_global.npz")
    inv = glob["inv_freq"]
    tab_c = np.stack([rope_row(inv, t)[0] for t in range(T)])
    tab_s = np.stack([rope_row(inv, t)[1] for t in range(T)])
    rope_mismatch = int((tab_c != glob["cos"][:T, :64]).sum() + (tab_s != glob["sin"][:T, :64]).sum())
    res = {"rope_table_entries_differing_from_model": rope_mismatch, "tokens": T}
    print(f"rope table: {rope_mismatch} of {2 * T * 64} bf16 entries differ from the model's own cos/sin")
    f = lambda b: G.bf16_to_f32(b).astype(np.float64)  # noqa: E731

    def err(a, ref, h0):
        da, dr = a - h0, ref - h0                     # the layer's own contribution (the skip stream dominates h)
        e = np.linalg.norm(da - dr, axis=1) / np.linalg.norm(dr, axis=1)
        return {"median": float(np.median(e)), "max": float(e.max()), "token0": float(e[0])}

    for L in layers:
        W = unpack_layer(big / f"layer_L{L}.npz")
        h0 = f(W["h_in"][:T])
        ref = layer_ref64(h0, W, inv)
        r = {"gpu_bf16": err(f(W["h_out"][:T]), ref, h0)}
        for fn in ("F16", "F8X"):
            r[fn] = err(f(run_layer(W, T, G.FORMATS[fn], inv)), ref, h0)
        res[f"L{L}"] = r
        print(f"layer {L}: rel err of the layer delta vs fp64 math (median / max / token 0): " +
              "  ".join(f"{k} {v['median']:.4f}/{v['max']:.4f}/{v['token0']:.4f}" for k, v in r.items()))
    if out:
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    big = sys.argv[1] if len(sys.argv) > 1 else "/mnt/c/Users/konst/nq_runs/hw_data"
    evaluate(big, out=Path(__file__).resolve().parent / "data" / "qwen3-1.7b-nq-1.0" / "layer_eval.json")
