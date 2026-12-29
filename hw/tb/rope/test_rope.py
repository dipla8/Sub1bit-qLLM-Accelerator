"""L2 rope vs layer_golden.rope: per position, the model's own cos/sin rows (and random ones), random and real heads,
bypassed (v) heads."""
import random
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, drive, first_mismatch, start  # noqa: E402
from bf16tb import layer_npz, model_global, pack, rand_bf16, unpack  # noqa: E402
import layer_golden as LG  # noqa: E402

HD, PL = 128, 32
NBH = HD // PL
LAT = 12                       # final input beat of a head -> its first output beat (rope.sv header)


async def run_pos(dut, cs, sn, heads, byps, p_valid, p_ready, seed):
    dut.cs.value = pack(cs)
    dut.sn.value = pack(sn)
    beats, exp = [], []
    for x, byp in zip(heads, byps):
        y = x if byp else LG.rope(np.asarray(x, np.uint16), np.asarray(cs), np.asarray(sn))
        for b in range(NBH):
            sl = slice(b * PL, (b + 1) * PL)
            beats.append(dict(s_x=pack(x[sl]), s_byp=int(byp)))
            exp.append(pack(y[sl]))
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), lambda d: d.m_y.value.integer, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    if err is not None:
        i = next(k for k, (g, e) in enumerate(zip(got, exp)) if g != e)
        bad = [(l, hex(g), hex(e)) for l, (g, e) in enumerate(zip(unpack(got[i], PL), unpack(exp[i], PL))) if g != e]
        err = f"head {i // NBH} beat {i % NBH}: (lane, got, expected) {bad[:6]}"
    assert err is None, err
    return tin, tout


@cocotb.test()
async def model_positions_full_rate(dut):
    """The model's cos/sin at several positions, random heads with wide exponent spreads, every 4th one bypassed.
    Bit-exact, latency LAT, II = 2 * HD/PL per head."""
    await start(dut)
    g = model_global()
    rng = np.random.default_rng(1)
    for pos in (0, 1, 7, 64, 127):
        cs, sn = g["cos"][pos][:HD // 2], g["sin"][pos][:HD // 2]
        heads = [rand_bf16(rng, HD, -s, s, p_zero=0.05) for s in (2, 8, 30, 60, 4, 4, 12, 1)]
        byps = [k % 4 == 3 for k in range(len(heads))]
        tin, tout = await run_pos(dut, cs, sn, heads, byps, 1.0, 1.0, pos)
        for h in range(len(heads)):
            lat = tout[h * NBH] - tin[(h + 1) * NBH - 1]
            assert lat == LAT, f"pos {pos} head {h}: latency {lat} != {LAT}"
            if h:
                assert tin[h * NBH] - tin[(h - 1) * NBH] == 2 * NBH, f"head period {tin[h * NBH] - tin[(h - 1) * NBH]}"


@cocotb.test()
async def random_tables_stalls(dut):
    """Random cos/sin rows (wide exponents, so the sum's sticky path and cancellation are exercised), gaps, slow sink."""
    await start(dut)
    rng = np.random.default_rng(2)
    for k in range(6):
        cs, sn = rand_bf16(rng, HD // 2, -12, 1, p_zero=0.05), rand_bf16(rng, HD // 2, -40, 1, p_zero=0.05)
        heads = [rand_bf16(rng, HD, -25, 25, p_zero=0.05) for _ in range(5)]
        for h in heads[:2]:                                     # x[i+64] = x[i]: exact cancellation when c = s
            h[HD // 2:] = h[:HD // 2]
        if k == 0:
            sn = cs.copy()
        await run_pos(dut, cs, sn, heads, [k == 5 and j == 1 for j in range(5)], 0.6, 0.5, 10 + k)


@cocotb.test()
async def real_heads(dut):
    """Real per-head slices of layer-0/3 hidden states and attention outputs at their own positions."""
    await start(dut)
    g = model_global()
    rng = np.random.default_rng(3)
    for L in (0, 3):
        d = layer_npz(L)
        for t in rng.choice(d["h_in"].shape[0], 3, replace=False):
            heads = [d[k][t][h * HD:(h + 1) * HD] for k in ("h_in", "o_in") for h in rng.choice(16, 3, replace=False)]
            await run_pos(dut, g["cos"][t][:HD // 2], g["sin"][t][:HD // 2], heads, [False] * len(heads), 0.8, 0.8,
                          int(t))
