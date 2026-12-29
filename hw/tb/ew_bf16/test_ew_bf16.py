"""L5 ew_bf16 vs layer_golden: OP=0 skip_add (random pairs over the whole exponent range, cancellation, real hidden
states) and OP=1 silu_mul (every finite bf16 gate value against the sigma table, random and real up values)."""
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

OP = int(os.environ.get("OP", "0"))
PL = 32
LAT = 9 if OP == 0 else 13      # input beat -> its output beat (ew_bf16.sv header)


def golden(a, b):
    return LG.skip_add(a, b) if OP == 0 else LG.silu_mul(a, b)


async def run(dut, a, b, p_valid, p_ready, seed):
    a, b = np.asarray(a, np.uint16), np.asarray(b, np.uint16)
    n = len(a) // PL * PL
    y = golden(a[:n], b[:n])
    beats = [dict(s_a=pack(a[i:i + PL]), s_b=pack(b[i:i + PL])) for i in range(0, n, PL)]
    exp = [pack(y[i:i + PL]) for i in range(0, n, PL)]
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), lambda d: d.m_y.value.integer, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    if err is not None:
        i = next(k for k, (g, e) in enumerate(zip(got, exp)) if g != e)
        bad = [(l, hex(a[i * PL + l]), hex(b[i * PL + l]), hex(g), hex(e))
               for l, (g, e) in enumerate(zip(unpack(got[i], PL), unpack(exp[i], PL))) if g != e]
        err = f"beat {i}: (lane, a, b, got, expected) {bad[:5]}"
    assert err is None, err
    return tin, tout


@cocotb.test()
async def full_rate_latency(dut):
    """Full rate: bit-exact, latency LAT, II = 1. skip_add: random pairs (narrow and full exponent range, a = -b,
    a ~ -b). silu_mul: every finite bf16 gate value (incl. +-0, subnormals, |g| >= 16) with random up values."""
    await start(dut)
    rng = np.random.default_rng(1)
    if OP == 0:
        a = np.concatenate([rand_bf16(rng, 4096, -8, 8), rand_bf16(rng, 4096, -126, 127, p_zero=0.05, p_sub=0.03)])
        b = np.concatenate([rand_bf16(rng, 4096, -8, 8), rand_bf16(rng, 4096, -126, 127, p_zero=0.05, p_sub=0.03)])
        b[:512] = a[:512] ^ 0x8000                                # exact cancellation
        b[512:1024] = (a[512:1024] ^ 0x8000) + rng.integers(-2, 3, 512).astype(np.uint16)   # near cancellation
        b[1024:1536] = (a[1024:1536] & 0x8000) ^ 0x8000 | ((a[1024:1536] & 0x7FFF) - (20 << 7))  # far apart
        bad = (((b >> 7) & 0xFF) == 0xFF) | (((a >> 7) & 0xFF) < 21)[:len(b)] & (np.arange(len(b)) >= 512)
        b[bad & (np.arange(len(b)) < 1536)] = 0                   # wrapped patterns (a was +-0 or tiny) -> 0
    else:
        g = np.arange(1 << 16, dtype=np.uint32)
        a = g[((g >> 7) & 0xFF) != 0xFF].astype(np.uint16)
        a = a[rng.permutation(len(a))]
        b = rand_bf16(rng, len(a), -30, 30, p_zero=0.02, p_sub=0.01)
    tin, tout = await run(dut, a, b, 1.0, 1.0, 1)
    assert all(t1 - t0 == 1 for t0, t1 in zip(tin, tin[1:])), "inputs not accepted every cycle"
    lats = {o - i for i, o in zip(tin, tout)}
    assert lats == {LAT}, f"latency {lats} != {LAT}"


@cocotb.test()
async def stalls(dut):
    await start(dut)
    rng = np.random.default_rng(2)
    a, b = rand_bf16(rng, 2048, -40, 40), rand_bf16(rng, 2048, -40, 40)
    await run(dut, a, b, 0.5, 0.4, 2)


@cocotb.test()
async def real_values(dut):
    """skip_add: h_in + o_in rows (layer 0, 3); silu_mul: the real down_proj input values as gate, h_in as up."""
    await start(dut)
    a, b = [], []
    for L in (0, 3):
        d = layer_npz(L)
        for t in (0, 5, 77):
            if OP == 0:
                a.append(d["h_in"][t])
                b.append(d["o_in"][t])
            else:
                a.append(d["m_in"][t][:2048])
                b.append(d["h_in"][t])
    await run(dut, np.concatenate(a), np.concatenate(b), 0.9, 0.9, 3)
