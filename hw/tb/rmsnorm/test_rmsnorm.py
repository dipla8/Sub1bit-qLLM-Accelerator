"""L1 rmsnorm vs layer_golden.rmsnorm: random vectors (wide exponent spreads, zeros, subnormals, all-zero,
extremes) and real Qwen3-1.7B layer inputs with the model's own norm weights. N from the environment (2048 or 128)."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, drive, first_mismatch, start  # noqa: E402
from bf16tb import layer_npz, pack, rand_bf16, unpack  # noqa: E402
import layer_golden as LG  # noqa: E402

N = int(os.environ.get("N", "2048"))
PL = 32
NB = N // PL
LAT = NB + 34                 # final input beat -> first output beat (rmsnorm.sv header)


def vec_beats(xs, ws):
    beats, exp = [], []
    for x, w in zip(xs, ws):
        y = LG.rmsnorm(np.asarray(x, np.uint16)[None], np.asarray(w, np.uint16))[0]
        for b in range(NB):
            sl = slice(b * PL, (b + 1) * PL)
            beats.append(dict(s_x=pack(x[sl]), s_w=pack(w[sl])))
            exp.append(pack(y[sl]))
    return beats, exp


async def run(dut, xs, ws, p_valid, p_ready, seed):
    beats, exp = vec_beats(xs, ws)
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), lambda d: d.m_y.value.integer, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    if err is not None:
        i = next(k for k, (g, e) in enumerate(zip(got, exp)) if g != e)
        bad = [(l, hex(g), hex(e)) for l, (g, e) in enumerate(zip(unpack(got[i], PL), unpack(exp[i], PL))) if g != e]
        err = f"vector {i // NB} beat {i % NB}: (lane, got, expected) {bad[:6]}"
    assert err is None, err
    return tin, tout


def random_set(rng, n):
    xs, ws = [], []
    for k in range(n):
        spread = [3, 10, 40, 120][k % 4]
        x = rand_bf16(rng, N, -spread, spread, p_zero=0.05, p_sub=0.02)
        if k % 5 == 1:
            x[rng.integers(0, N, 3)] |= np.uint16(0x4000)      # a few massive values (exponent + 128)
        xs.append(x)
        ws.append(rand_bf16(rng, N, -4, 2, p_zero=0.01, p_sub=0.0))
    z = np.zeros(N, np.uint16)
    sub = (rng.integers(1, 128, N) | (rng.integers(0, 2, N) << 15)).astype(np.uint16)
    one = z.copy()
    one[N // 3] = 0x3F80
    tiny = rand_bf16(rng, N, -126, -110)                       # eps dominates the mean
    huge = rand_bf16(rng, N, 100, 127)                         # outputs saturate
    w = rand_bf16(rng, N, -2, 2, p_zero=0.0, p_sub=0.0)
    return xs + [z, sub, one, tiny, huge], ws + [w] * 5


@cocotb.test()
async def full_rate_latency(dut):
    """Back-to-back vectors at full rate: bit-exact, latency NB + 34, output beats of a vector back to back."""
    await start(dut)
    xs, ws = random_set(np.random.default_rng(1), 8)
    tin, tout = await run(dut, xs, ws, 1.0, 1.0, 10)
    for v in range(len(xs)):
        lat = tout[v * NB] - tin[(v + 1) * NB - 1]
        assert lat == LAT, f"vector {v}: latency {lat} != {LAT}"
        assert tout[(v + 1) * NB - 1] - tout[v * NB] == NB - 1, f"vector {v}: output beats not back to back"


@cocotb.test()
async def stalls(dut):
    """Random input gaps and a slow consumer."""
    await start(dut)
    xs, ws = random_set(np.random.default_rng(2), 6)
    await run(dut, xs, ws, 0.6, 0.4, 20)


@cocotb.test()
async def real_vectors(dut):
    """Real hidden states (layers 0, 1, 3) with input_layernorm / post_attention_layernorm (N = 2048), or per-head
    slices of them with q_norm / k_norm (N = 128)."""
    await start(dut)
    rng = np.random.default_rng(3)
    xs, ws = [], []
    for L in (0, 1, 3):
        d = layer_npz(L)
        for t in rng.choice(d["h_in"].shape[0], 4, replace=False):
            if N == 2048:
                xs += [d["h_in"][t], d["o_in"][t]]
                ws += [d["w_in"], d["w_post"]]
            else:
                hd = rng.integers(0, 2048 // N)
                xs += [d["h_in"][t][hd * N:(hd + 1) * N], d["o_in"][t][hd * N:(hd + 1) * N]]
                ws += [d["q_norm"], d["k_norm"]]
    await run(dut, xs, ws, 0.8, 0.7, 30)

