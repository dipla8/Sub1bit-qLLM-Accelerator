"""L4 attn_head vs attn_golden (G8): both output heads of each query, bit-exact. KV format from env (KW, VW)."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import BIG, collect, drive, first_mismatch, start  # noqa: E402
import attn_golden as A  # noqa: E402
import packer as P  # noqa: E402
import vectors as Vx  # noqa: E402

KW = int(os.environ.get("KW", "8"))
VW = int(os.environ.get("VW", "8"))
G, HD, PL = 2, 128, 32
WLK, WLV = 512 // KW, 512 // VW
QK, QV = 2 ** (KW - 1) - 1, 2 ** (VW - 1) - 1
NOB = G * HD // PL
LAT = {(8, 8): 39, (4, 4): 40}[(KW, VW)]   # int4 K: 128 lanes per word, one more tree level
LOW = ("x_valid", "s_valid", "m_ready")


def bf16(x):
    return A._f32_to_bf16_bits(np.asarray(x, np.float32))


def x_beats(q_bits):
    flat = np.asarray(q_bits).reshape(-1)
    return [dict(x_q=P.ulanes_to_int(flat[b * PL:(b + 1) * PL], 16)) for b in range(NOB)]


def kv_beats(c):
    out, T = [], c["k"].shape[0]
    for j in range(T):
        for w in range(HD // WLK):
            out.append(dict(s_data=P.lanes_to_int(c["k"][j, w * WLK:(w + 1) * WLK], KW), s_scale=int(c["ks"][j]),
                            s_last=0))
        for w in range(HD // WLV):
            out.append(dict(s_data=P.lanes_to_int(c["v"][j, w * WLV:(w + 1) * WLV], VW), s_scale=int(c["vs"][j]),
                            s_last=int(j == T - 1 and w == HD // WLV - 1)))
    return out


def out_beats(o):
    flat = o.reshape(-1)
    return [tuple(int(v) for v in flat[b * PL:(b + 1) * PL]) for b in range(NOB)]


def read(dut):
    x = dut.m_o.value.integer
    return tuple((x >> (16 * i)) & 0xFFFF for i in range(PL))


async def run(dut, cases, p_valid, p_ready, seed, tkv=None, tout=None):
    """All queries back to back: q heads on x_*, KV streams on s_*; returns the golden results."""
    gold = [A.attend(c["q_bits"], c["k"], c["ks"], c["v"], c["vs"]) for c in cases]
    xb = [b for c in cases for b in x_beats(c["q_bits"])]
    kb = [b for c in cases for b in kv_beats(c)]
    exp = [b for g in gold for b in out_beats(g["out"])]
    cocotb.start_soon(drive(dut, xb, p_valid, random.Random(seed), None, valid="x_valid", ready="x_ready"))
    cocotb.start_soon(drive(dut, kb, p_valid, random.Random(seed + 1), tkv))
    got = await collect(dut, len(exp), read, p_ready, random.Random(seed + 2), tout)
    err = first_mismatch(got, exp)
    if err is not None:
        n = next(i for i, (a, b) in enumerate(zip(got, exp)) if a != b)
        lanes = [(i, hex(a), hex(b)) for i, (a, b) in enumerate(zip(got[n], exp[n])) if a != b][:6]
        raise AssertionError(f"query {n // NOB} beat {n % NOB}: lanes (i, got, exp) {lanes}")
    return gold


def rand_case(rng, T, kscale=0.03, vspan=3.0, qscale=1.0):
    """Random query with a softmax spread of a few units (logit std ~ 105 * kscale) and V scales over 2^+-vspan."""
    q = rng.normal(0, qscale, (G, HD))
    return {"q_bits": bf16(q), "k": rng.integers(-QK, QK + 1, (T, HD)), "v": rng.integers(-QV, QV + 1, (T, HD)),
            "ks": bf16(kscale * 2.0 ** rng.uniform(-1, 1, T)), "vs": bf16(2.0 ** rng.uniform(-vspan, vspan, T))}


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def full_rate_latency(dut):
    """Two queries back to back with continuous valid: the KV stream is accepted at 1 word per cycle, the first output
    beat is exactly LAT cycles after the final KV word, and the output beats are consecutive."""
    await start(dut, LOW)
    rng = np.random.default_rng(1)
    cases = [rand_case(rng, 40), rand_case(rng, 25)]
    tkv, tout = [], []
    await run(dut, cases, 1.0, 1.0, 0, tkv, tout)
    n0 = 40 * (HD // WLK + HD // WLV)
    for q, (a, b) in enumerate(((0, n0), (n0, len(tkv)))):
        t = tkv[a:b]
        assert t[-1] - t[0] + 1 == len(t), f"query {q}: KV stream stalled {t[-1] - t[0] + 1 - len(t)} cycles"
        o = tout[q * NOB:(q + 1) * NOB]
        assert o[0] - t[-1] == LAT, f"query {q}: latency {o[0] - t[-1]} != {LAT}"
        assert o[-1] - o[0] + 1 == NOB, f"query {q}: output beats not consecutive"
    dut._log.info(f"k{KW}v{VW}: KV at 1 word/cycle, latency {LAT}, {NOB} output beats; query period "
                  f"{tout[NOB] - tout[0]} cycles for T = 25 (KV {len(tkv) - n0} words)")


@cocotb.test(timeout_time=4, timeout_unit="ms")
async def random_backpressure(dut):
    """Valid gaps on both inputs and a slow reader; T = 1, 17, 70."""
    await start(dut, LOW)
    rng = np.random.default_rng(2)
    await run(dut, [rand_case(rng, 1), rand_case(rng, 17), rand_case(rng, 70, kscale=0.08)], 0.6, 0.5, 10)


def corner_cases(rng):
    cs = []
    c = rand_case(rng, 30)                                   # one dominant token: the rest underflow to weight 0
    c["k"][11] = np.sign(A.G.bf16_to_f32(c["q_bits"][0])).astype(np.int64) * QK
    c["ks"][11] = bf16(2.0)
    cs.append(c)
    c = rand_case(rng, 33)                                   # all scores equal (k = 0): uniform weights
    c["k"][:] = 0
    cs.append(c)
    c = rand_case(rng, 20, vspan=120.0)                      # V scales over 2^+-120: big rescale shifts
    cs.append(c)
    c = rand_case(rng, 9)                                    # saturate (V scale = max finite) ...
    c["vs"][:] = 0x7F7F
    c["v"][:] = QV
    c["v"][:, ::3] = -QV
    cs.append(c)
    c = rand_case(rng, 9)                                    # ... and flush to zero (subnormal V scales)
    c["vs"][:] = 0x0001
    cs.append(c)
    c = rand_case(rng, 12, qscale=1e30)                      # logits clamped at +-2^31 (huge q, huge k scale)
    c["ks"][:] = bf16(1e30)
    cs.append(c)
    c = rand_case(rng, 15)                                   # zero query; zero V scales on some tokens; negative V
    c["q_bits"][:] = 0
    c["vs"][::4] = 0
    c["v"] = -np.abs(c["v"])
    cs.append(c)
    c = rand_case(rng, 1)                                    # a single token
    cs.append(c)
    c = rand_case(rng, 25, kscale=0.0)                       # zero K scales
    c["ks"][:] = 0
    cs.append(c)
    return cs


@cocotb.test(timeout_time=4, timeout_unit="ms")
async def corners(dut):
    """Dominant token, uniform scores, V scales over 2^+-120, saturation, flush, clamped logits, zero query,
    zero scales, negative V, T = 1."""
    await start(dut, LOW)
    gold = await run(dut, corner_cases(np.random.default_rng(3)), 0.8, 0.7, 20)
    T = np.concatenate([g["T"].reshape(-1) for g in gold])
    sat = sum(int(np.sum(g["out"] & 0x7FFF == 0x7F7F)) for g in gold)
    dut._log.info(f"clamped logits: {int(np.sum(np.abs(T) >= 2 ** 31 - 1))}, saturated outputs: {sat}, "
                  f"flushed: {int(np.sum(gold[4]['out'] == 0))}")
    assert np.any(np.abs(T) >= 2 ** 31 - 1) and sat > 0, "corner not exercised"


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def exp2_table(dut):
    """The RTL's 2^(16 - f/1024) table (built with real arithmetic at elaboration) equals the golden's exact one."""
    try:
        got = [int(dut.e2tab[f].value) for f in range(1 << A.F)]
    except (AttributeError, IndexError, TypeError) as e:
        dut._log.warning(f"e2tab not visible through VPI ({e}); covered by the data tests only")
        return
    bad = [f for f in range(1 << A.F) if got[f] != int(A.E2[f])]
    assert not bad, f"{len(bad)} table entries differ, first f = {bad[0]}"


@cocotb.test(timeout_time=20, timeout_unit="ms")
async def real_qwen3(dut):
    """Real Qwen3-1.7B q/k/v (layers 3 and 20, FWHT-rotated, K/V quantized per token): sink position 0, T = 64 and
    T = 512, with valid gaps."""
    await start(dut, LOW)
    cases = []
    for L, t, kv in ((3, 0, 0), (3, 63, 5), (3, 511, 2), (20, 511, 7), (20, 200, 3)):
        d = A.load_layer(BIG, L)
        cases.append(A.head_case(d, t, kv, KW=KW, VW=VW))
    gold = await run(dut, cases, 0.9, 0.9, 30)
    dut._log.info(f"5 real queries bit-exact (T = 1 .. 512); max logit spread "
                  f"{max(int(g['c'].max() - g['c'].min()) for g in gold)} (base 2)")
