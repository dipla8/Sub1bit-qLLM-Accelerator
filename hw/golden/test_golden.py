"""Independent checks of lowrank_golden and attn_golden against exact rational arithmetic (fractions.Fraction).

The RTL is verified against lowrank_golden, so lowrank_golden itself must be right. Every check here
recomputes the spec (FORMATS.md) with a different method: exact Fractions and Python's round()
(which rounds ties to even), or the standard float32 -> bf16 bit trick.

Run: python hw/golden/test_golden.py      (or pytest hw/golden/test_golden.py)
"""
import os
import sys
from decimal import ROUND_HALF_EVEN, Decimal, getcontext
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowrank_golden as G  # noqa: E402
import vectors as Vx  # noqa: E402
import attn_golden as A  # noqa: E402

RNG = np.random.default_rng(2026)


def flog2(f):
    """floor(log2 |f|) for a non-zero Fraction, exactly."""
    f = abs(f)
    k = f.numerator.bit_length() - f.denominator.bit_length()
    while Fraction(2) ** k > f:
        k -= 1
    while Fraction(2) ** (k + 1) <= f:
        k += 1
    return k


def ref_bf16(v):
    """bf16 bits of the exact rational v, rounded to nearest even (normal range only)."""
    if v == 0:
        return 0
    s = 1 if v < 0 else 0
    v = abs(v)
    k = flog2(v)
    m = round(v / Fraction(2) ** (k - 7))      # 8 significant bits, ties to even
    if m == 256:
        m, k = 128, k + 1
    return (s << 15) | ((k + 127) << 7) | (m - 128)


def frac_bf16(bits):
    """Exact value of one bf16 bit pattern, decoded independently of lowrank_golden.bf16_fields."""
    s, ef, f = (bits >> 15) & 1, (bits >> 7) & 0xFF, bits & 0x7F
    M, E = (f, 1 - 127 - 7) if ef == 0 else (f | 0x80, ef - 127 - 7)
    return (-1) ** s * M * Fraction(2) ** E


def test_rne_shift():
    v = RNG.integers(0, 2**40, 20000)
    v[:2000] = RNG.integers(0, 64, 2000)                  # small values: many exact ties
    sh = RNG.integers(-5, 45, 20000)
    got = G.rne_shift(v, sh)
    for a, s, g in zip(v.tolist(), sh.tolist(), got.tolist()):
        ref = a << -s if s <= 0 else round(Fraction(a, 2**s))
        assert g == ref, (a, s, g, ref)
    # explicit ties: 2.5 -> 2, 3.5 -> 4, 0.5 -> 0, 1.5 -> 2
    assert G.rne_shift(np.array([5, 7, 1, 3]), 1).tolist() == [2, 4, 0, 2]


def test_to_bf16_vs_fraction():
    mag = RNG.integers(0, 2**50, 20000)
    mag[:3000] = RNG.integers(0, 2**10, 3000)
    E = RNG.integers(-60, 40, 20000)
    sign = RNG.integers(0, 2, 20000)
    got = G.to_bf16(sign, mag, E)
    for s, m, e, g in zip(sign.tolist(), mag.tolist(), E.tolist(), got.tolist()):
        ref = ref_bf16((-1) ** s * m * Fraction(2) ** e) if m else 0
        assert g == ref, (s, m, e, hex(g), hex(ref))


def test_to_bf16_vs_float32_bit_trick():
    """Values exactly representable in float32 (mag < 2^24): compare with the standard f32 -> bf16 RNE."""
    mag = RNG.integers(1, 2**24, 50000)
    E = RNG.integers(-40, 40, 50000)
    sign = RNG.integers(0, 2, 50000)
    f = (np.where(sign == 1, -1.0, 1.0) * np.ldexp(mag.astype(np.float64), E)).astype(np.float32)
    assert np.array_equal(f.astype(np.float64), np.where(sign == 1, -1.0, 1.0) * np.ldexp(mag.astype(np.float64), E))
    assert np.array_equal(G.to_bf16(sign, mag, E), Vx.f32_to_bf16_bits(f))


def ref_stage_a(xb, spb, fmt):
    """Spec stage a with exact Fractions, one vector. Returns q list and per-element exponent list."""
    p = [frac_bf16(a) * frac_bf16(b) for a, b in zip(xb.tolist(), spb.tolist())]
    n = len(p)
    g = n if fmt.group == 0 else fmt.group
    qmax = 2 ** (fmt.xw - 1) - 1
    e_g = []
    for gi in range(n // g):
        nz = [flog2(v) for v in p[gi * g:(gi + 1) * g] if v != 0]
        e_g.append(max(nz) - (fmt.xw - 2) if nz else None)
    e_top = max(e for e in e_g if e is not None)
    e_g = [e_top - fmt.dz if e is None else max(e, e_top - fmt.dz) for e in e_g]
    q, e_el = [], []
    for i, v in enumerate(p):
        e = e_g[i // g]
        mag = min(round(abs(v) / Fraction(2) ** e), qmax)
        q.append(-mag if v < 0 else mag)
        e_el.append(e)
    return q, e_el, e_top - fmt.dz


def test_stage_a_and_linear_vs_fraction():
    for fmt in G.FORMATS.values():
        for seed in range(6):
            IN, OUT, R = 128, 16, 7
            c = Vx.random_case(IN, OUT, R, fmt, T=2, seed=100 + seed)
            for t in range(2):
                q, e_el, e_z = ref_stage_a(c["x"][t], c["sp"], fmt)
                assert c["q"][t].tolist() == q, f"{fmt.name} stage a q"
                assert c["e_el"][t].tolist() == e_el and int(c["e_z"][t, 0]) == e_z
                # whole linear: exact rational output, rounded once
                xq = [qi * Fraction(2) ** ei for qi, ei in zip(q, e_el)]
                z = [sum(int(c["V"][k, i]) * xq[i] for i in range(IN)) for k in range(R)]
                for j in range(OUT):
                    y = frac_bf16(int(c["so"][j])) * sum(int(c["U"][j, k]) * z[k] for k in range(R))
                    assert int(c["out"][t, j]) == ref_bf16(y), f"{fmt.name} out[{j}]"


def test_stage_a_real_vectors():
    """Real Qwen3 activations (incl. the attention-sink token 0 and the L3 outliers)."""
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "qwen3-1.7b-nq-1.0", "L3_down_proj.npz"))
    for fmt in G.FORMATS.values():
        for t in (0, 344, 43):
            q, e_el, e_z = ref_stage_a(d["x_bf16bits"][t], d["s_pre_bf16bits"], fmt)
            qg, eg, _, ezg = G.stage_a(d["x_bf16bits"][t:t + 1], d["s_pre_bf16bits"], fmt)
            assert qg[0].tolist() == q and eg[0].tolist() == e_el and int(ezg[0, 0]) == e_z



# ---------------------------------------------------------------- L4 attention unit (attn_golden)
def _attn_rand(rng, T, vspan=3.0):
    q = rng.normal(0, 1, (2, A.HD))
    return {"q_bits": A._f32_to_bf16_bits(q.astype(np.float32)), "k": rng.integers(-127, 128, (T, A.HD)),
            "v": rng.integers(-127, 128, (T, A.HD)),
            "ks": A._f32_to_bf16_bits(np.float32(0.03) * 2.0 ** rng.uniform(-1, 1, T)),
            "vs": A._f32_to_bf16_bits(2.0 ** rng.uniform(-vspan, vspan, T))}


def _fields(bits):
    """(M, E) of a positive bf16, decoded independently: value = M * 2^E."""
    ef, f = (int(bits) >> 7) & 0xFF, int(bits) & 0x7F
    return (f | 0x80, ef - 134) if ef else (f, -133)


def test_attn_constants_decimal():
    """The 2^(16 - f/1024) table and CM = round(log2(e) / sqrt(128) * 2^19) from 60-digit decimal arithmetic
    (attn_golden builds the table by exact integer comparison instead)."""
    getcontext().prec = 60
    ln2 = Decimal(2).ln()
    for f in range(1 << A.F):
        x = (ln2 * (Decimal(A.PB) - Decimal(f) / Decimal(1 << A.F))).exp()
        assert int(x.to_integral_value(rounding=ROUND_HALF_EVEN)) == int(A.E2[f]), f
    assert (1 << 15) < int(A.E2.min()) and int(A.E2.max()) == 1 << 16
    cm = (Decimal(1 << A.CM_SH) / (ln2 * Decimal(A.HD).sqrt())).to_integral_value(rounding=ROUND_HALF_EVEN)
    assert int(cm) == A.CM == 66856


def test_attn_online_exact_bounds():
    """One-pass softmax vs exact rationals: the running maxima are the true maxima, the denominator l and every
    accumulator lane are within their truncation bounds of the exact sums (l in (L - 2T, L], |acc - A| < sum(|v| + 1)),
    the bf16 output is the RNE of acc * R * 2^E, and the result is invariant to a shift of all logits."""
    rng = np.random.default_rng(7)
    for T, vspan in ((1, 3.0), (5, 3.0), (37, 3.0), (64, 40.0), (300, 3.0)):
        cs = _attn_rand(rng, T, vspan)
        g = A.attend(cs["q_bits"], cs["k"], cs["ks"], cs["v"], cs["vs"])
        c, e = g["c"], g["e"]
        T_ = g["T"]
        assert np.all(c * (1 << A.F) - (-T_ & ((1 << A.F) - 1)) == T_)
        MvEv = [_fields(b) for b in cs["vs"]]
        for h in range(2):
            ml = int(c[:, h].max())
            ma = max(int(c[j, h]) + MvEv[j][1] for j in range(T))
            assert (int(g["ml"][h]), int(g["ma"][h])) == (ml, ma)
            L = sum(Fraction(int(e[j, h])) * Fraction(2) ** (int(c[j, h]) - ml) for j in range(T))
            l = int(g["l"][h])
            assert L - 2 * T < l <= L, (T, h, l, float(L))
            w = [Fraction(int(e[j, h]) * MvEv[j][0]) * Fraction(2) ** (int(c[j, h]) + MvEv[j][1] - ma) for j in range(T)]
            for i in range(0, A.HD, 7):
                Ai = sum(w[j] * int(cs["v"][j, i]) for j in range(T))
                bound = sum(abs(int(cs["v"][j, i])) + 1 for j in range(T))
                assert abs(int(g["acc"][h, i]) - Ai) < bound, (T, h, i)
            R = Fraction(1 << (A.LW + 16)) // (l << (A.LW - l.bit_length()))
            E = ma - ml - l.bit_length() - 16
            for i in range(0, A.HD, 5):
                y = int(g["acc"][h, i]) * R * Fraction(2) ** E
                assert int(g["out"][h, i]) == ref_bf16(y), (T, h, i)
        acc2, l2, ma2, ml2 = A.online(c + 9, e, cs["vs"], cs["v"])
        assert np.array_equal(acc2, g["acc"]) and np.array_equal(l2, g["l"]) and np.array_equal(ma2 - ml2, g["ma"] - g["ml"])


def test_attn_accuracy_vs_float64():
    """End to end vs a float64 softmax on the same (quantized) q, K, V: relative L2 error well under 1%."""
    rng = np.random.default_rng(8)
    worst = 0.0
    for T in (3, 50, 400):
        cs = _attn_rand(rng, T)
        g = A.attend(cs["q_bits"], cs["k"], cs["ks"], cs["v"], cs["vs"])
        q = G.bf16_to_f32(cs["q_bits"]).astype(np.float64)
        k = cs["k"] * G.bf16_to_f32(cs["ks"]).astype(np.float64)[:, None]
        v = cs["v"] * G.bf16_to_f32(cs["vs"]).astype(np.float64)[:, None]
        ref = A._attn64(q, k, v)
        out = G.bf16_to_f32(g["out"]).astype(np.float64)
        worst = max(worst, A._rel(out, ref))
    assert worst < 0.005, worst

# ---------------------------------------------------------------- G6 layer units (layer_golden)
import layer_golden as LG  # noqa: E402


def _rand_bf16_normal(rng, n, emin=-30, emax=30):
    """Random normal bf16 bit patterns with exponents spread over [emin, emax]."""
    ef = rng.integers(127 + emin, 127 + emax + 1, n)
    return ((rng.integers(0, 2, n) << 15) | (ef << 7) | rng.integers(0, 128, n)).astype(np.uint16)


def test_skip_add_and_rope_vs_fraction():
    """sum2 (sticky after SW bits) == exact rational sum rounded once, incl. cancellation and huge exponent gaps."""
    rng = np.random.default_rng(7)
    n = 4000
    a = _rand_bf16_normal(rng, n, -40, 40)
    b = _rand_bf16_normal(rng, n, -40, 40)
    b[:400] = a[:400] ^ 0x8000                     # exact cancellation -> +0
    b[400:800] = (a[400:800] ^ 0x8000) + rng.integers(-3, 4, 400).astype(np.uint16)   # near-cancellation
    got = LG.skip_add(a, b)
    for i in range(n):
        assert got[i] == ref_bf16(frac_bf16(int(a[i])) + frac_bf16(int(b[i]))), (i, a[i], b[i], got[i])
    x = _rand_bf16_normal(rng, 128 * 20, -12, 12).reshape(20, 128)
    c = _rand_bf16_normal(rng, 64, -30, 0)
    s_ = _rand_bf16_normal(rng, 64, -30, 0)
    c[:8], s_[8:16] = 0x3F80, 0                    # cos = 1 and sin = 0 (position 0)
    out = LG.rope(x, c, s_)
    for r in range(20):
        for i in range(64):
            xi, xj = frac_bf16(int(x[r, i])), frac_bf16(int(x[r, i + 64]))
            ci, si = frac_bf16(int(c[i])), frac_bf16(int(s_[i]))
            assert out[r, i] == ref_bf16(xi * ci - xj * si), (r, i)
            assert out[r, i + 64] == ref_bf16(xj * ci + xi * si), (r, i + 64)


def test_rmsnorm_scale_and_accuracy():
    """r = isqrt(2^80 // m) satisfies r^2 m <= 2^80 < (r+1)^2 m; KN is the rounded 2^(32+LGN)/N; outputs are within
    one bf16 rounding (+ the 2^-16 square truncation) of float64 math, for N = 128, 2048 and 2560."""
    rng = np.random.default_rng(8)
    for N in (128, 2048, 2560):
        lgn, kn = LG.norm_consts(N)
        assert abs(Fraction(kn) - Fraction(2 ** (32 + lgn), N)) <= Fraction(1, 2)
        x = Vx.random_bf16((6, N), rng)
        x[0] = Vx.f32_to_bf16_bits(rng.standard_normal(N).astype(np.float32) * 1e-5)   # eps matters here
        w = Vx.f32_to_bf16_bits((1 + 0.3 * rng.standard_normal(N)).astype(np.float32))
        out = G.bf16_to_f32(LG.rmsnorm(x, w)).astype(np.float64)
        xf, wf = G.bf16_to_f32(x).astype(np.float64), G.bf16_to_f32(w).astype(np.float64)
        ref = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + float(np.float32(LG.EPS))) * wf
        nz = ref != 0
        assert np.all(np.abs(out[nz] - ref[nz]) <= np.abs(ref[nz]) * (2.0 ** -8 + 2.0 ** -14)), N
        for S, Emax in LG.rmsnorm_parts(x):
            r, _ = LG.rms_scale(S, Emax, N)
            assert r < 2 ** 25


def test_fwht_is_hadamard_matrix():
    """The butterflies equal the Sylvester matrix (attn_golden.hadamard * sqrt(128)) times the int16 lanes, and the
    bf16 outputs invert: H_u (H_u x) / 128 = x up to rounding (the 2^-7 is applied once, as for q and o)."""
    rng = np.random.default_rng(9)
    x = Vx.random_bf16((10, 128), rng)
    y, e = LG.fwht_int(x)
    qi, _, _, ez = G.stage_a(x, np.full(128, LG.ONE, np.uint16), G.FORMATS["F16"])
    Hu = np.rint(A.hadamard() * np.sqrt(128)).astype(np.int64)
    assert np.array_equal(y, qi @ Hu.T) and np.array_equal(e, ez[:, 0])
    back = G.bf16_to_f32(LG.fwht_bf16(LG.fwht_bf16(x, 0), -7)).astype(np.float64)
    xf = G.bf16_to_f32(x).astype(np.float64)
    assert np.linalg.norm(back - xf) <= 2.0 ** -7 * np.linalg.norm(xf)


def test_kv_quant_bounds():
    """|k| <= 127, the step D = ks / 2^e lies in [A/127, A/127 * (1 + 2^-7)], and every lane is within D/2 (+ the
    reciprocal's 2^-8 LSB slack) of y; exhaustive check of Mk = ceil(A15 / 127) for every 15-bit A15."""
    for a15 in range(1 << 14, 1 << 15):
        mk, sk, _ = LG.kv_scale(a15, 0)
        assert Fraction(mk << max(sk, 0), 1 << max(-sk, 0)) * 127 >= a15
    rng = np.random.default_rng(10)
    x = Vx.random_bf16((40, 128), rng)
    y, e = LG.fwht_int(x)
    k, ks = LG.kv_quant_int(y, e)
    assert np.abs(k).max() <= 127
    for r in range(40):
        D = frac_bf16(int(ks[r])) / Fraction(2) ** int(e[r])
        A_ = int(np.abs(y[r]).max())
        assert Fraction(A_, 127) * (1 - Fraction(1, 2 ** 14)) <= D <= Fraction(A_, 127) * (1 + Fraction(1, 2 ** 7))
        for i in range(128):
            assert abs(int(k[r, i]) * D - int(y[r, i])) <= D * (Fraction(1, 2) + Fraction(1, 2 ** 8)), (r, i)


def test_silu_mul_table_and_accuracy():
    """SIG_T against float64 sigma (within 1 unit), and silu_mul within one bf16 rounding of g*sigma(g)*u plus the
    table's interpolation error (2^-17 of |g u|)."""
    k = np.arange(len(LG.SIG_T))
    assert np.all(np.abs(LG.SIG_T - 2.0 ** 24 / (1 + np.exp(-k / 64.0))) <= 1)
    rng = np.random.default_rng(11)
    g = Vx.f32_to_bf16_bits((rng.standard_normal(20000) * 4).astype(np.float32))
    g[:50] = Vx.f32_to_bf16_bits(np.linspace(-40, 40, 50).astype(np.float32))
    u = Vx.f32_to_bf16_bits(rng.standard_normal(20000).astype(np.float32))
    out = G.bf16_to_f32(LG.silu_mul(g, u)).astype(np.float64)
    gf, uf = G.bf16_to_f32(g).astype(np.float64), G.bf16_to_f32(u).astype(np.float64)
    ref = gf / (1 + np.exp(-gf)) * uf
    assert np.all(np.abs(out - ref) <= np.abs(ref) * 2.0 ** -8 + np.abs(gf * uf) * 2.0 ** -17)



# ---------------------------------------------------------------- the lm_head over 4 channels, DDR images
import accel_golden as AG  # noqa: E402
import images as IM  # noqa: E402
import lmhead_golden as LH  # noqa: E402


def test_lmhead_channels_vs_fraction():
    """v4_token_nch against a from-scratch version in exact rationals: per channel sort by (score, id), rescore the K
    best, take the highest value, ties -> lower id. Few distinct rows, so ties inside and across channels are common."""
    rng = np.random.default_rng(12)
    ties = 0
    for _ in range(40):
        nv, h, k = int(rng.integers(40, 70)), 32, 5
        pick = rng.integers(0, 12, nv)                                 # 12 distinct rows only
        n4 = rng.integers(-7, 8, (12, h))[pick]
        w8 = rng.integers(-127, 128, (12, h)).astype(np.int8)[pick]
        a = rng.integers(1, 256, 12).astype(np.uint8)[pick]
        sb = Vx.f32_to_bf16_bits((2.0 ** rng.uniform(-9, 9, 12)).astype(np.float32))[pick]
        prep = {"w4": ((n4[:, 0::2] & 15) | ((n4[:, 1::2] & 15) << 4)).astype(np.uint8), "a": a, "w8": w8, "sbits": sb}
        q = rng.integers(-32767, 32768, h)
        cand = []
        for c in range(4):
            sc = {r: sum(int(x) * int(y) for x, y in zip(n4[r], q)) * int(a[r]) for r in range(c, nv, 4)}
            cand += sorted(sc, key=lambda r: (-sc[r], r))[:k]
        val = {r: sum(int(x) * int(y) for x, y in zip(w8[r], q)) * frac_bf16(int(sb[r])) for r in cand}
        top = [r for r in cand if val[r] == max(val.values())]
        ties += len({r % 4 for r in top}) > 1
        assert LH.v4_token_nch(q, prep, k, 4)["best"] == min(top)
    assert ties > 5, "no ties across channels"


def test_ddr_images_read_back():
    """split_blob and aux_image read back with the RTL's address arithmetic (weight_streamer, lm_pstream, lm_rfetch,
    accel_core): every record, row, scale and embedding word sits where the hardware looks for it."""
    for n, ocn in ((1000, 7), (48448, 7), (24224 * 28, 7), (12176 * 28, 0), (100, 2), (55, 0)):
        blob = IM.split_blob(range(n), ocn)
        ndd = n - (n // ocn if ocn else 0)
        d, o = iter(blob[:ndd]), iter(blob[ndd:])
        assert [next(o) if ocn and p % ocn == ocn - 1 else next(d) for p in range(n)] == list(range(n)), (n, ocn)
    rng = np.random.default_rng(13)
    nv, base = 1152, 65536
    sp = {"w4": rng.integers(0, 256, (nv, 1024), dtype=np.uint8), "a": rng.integers(1, 256, nv).astype(np.uint8),
          "sbits": rng.integers(0, 65536, nv).astype(np.uint16), "w8": rng.integers(-127, 128, (nv, 2048)).astype(np.int8)}
    emb = rng.integers(0, 65536, (nv, 2048)).astype(np.uint16)
    word = lambda x: int.from_bytes(np.ascontiguousarray(x).tobytes(), "little")  # noqa: E731
    for nch in (4, 8):                                   # memory channels = lm_head units
        pb, rb, tb = AG.aux_bases(nv, base, nch)
        size, lg = 0, nch.bit_length() - 1
        for c in range(nch):
            img = AG.aux_image(c, base, emb, sp, 1.0 / 1e6 ** (np.arange(0, 128, 2) / 128), 16, None, nch)
            size += len(img)
            for r in (c, c + nch * 63, c + nch * 64, nv - nch + c):
                g, i = divmod(r // nch, 64)
                assert img[pb + 1025 * g] >> (8 * i) & 255 == sp["a"][r]
                assert img[pb + 1025 * g + 1 + 16 * i + 15] == word(sp["w4"][r][960:])
                assert img[rb + 33 * (r >> lg)] == sp["sbits"][r] and img[rb + 33 * (r >> lg) + 32] == word(sp["w8"][r][1984:])
            if c == 0:
                assert all(img[tb + 64 * r + 3] == word(emb[r][96:128]) for r in (0, 1, nv - 1))
        assert size == nv * (16 + 33 + 64) + nch * -(-(nv // nch) // 64) + 16 * 4, "regions overlap"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
