"""U2 sign_accum vs the golden model (y = U . z). Words per column from env NW (OUT = NW * 512)."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import DATA, collect, drive, first_mismatch, start  # noqa: E402
import lowrank_golden as G  # noqa: E402
import packer as P  # noqa: E402
import vectors as Vx  # noqa: E402

NW = int(os.environ.get("NW", "2"))
LANES, ZW, ACCW = 512, 30, 40
OUT = NW * LANES
LAT = 2                            # final beat accepted -> first result word (sign_accum.sv)
ZMASK = (1 << ZW) - 1
REAL = {2: "L0_k_proj.npz", 4: "L0_q_proj.npz", 12: "L0_gate_proj.npz"}


def linear_beats(U, z):
    """U (OUT, R) ±1, z (R,) -> beats for one linear (R columns) + the NW expected result words."""
    R = len(z)
    nw = U.shape[0] // LANES                                     # runtime word count (s_wlast + 1), <= NW
    beats = []
    for k in range(R):
        for w in range(nw):
            beats.append(dict(s_sign=P.signs_to_int(U[w * LANES:(w + 1) * LANES, k]), s_z=int(z[k]) & ZMASK,
                              s_first=int(k == 0), s_last=int(k == R - 1), s_wlast=nw - 1))
    y = G.gemv_signs(np.asarray(z, np.int64)[None, :], U)[0]
    return beats, [[int(v) for v in y[w * LANES:(w + 1) * LANES]] for w in range(nw)]


def read(dut):
    return P.int_to_lanes(dut.m_y.value.integer, ACCW, LANES)


async def run(dut, beats, exp, p_valid, p_ready, seed):
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), read, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    assert err is None, err
    return tin, tout


def rand_linear(R, seed, zbits=29):
    rng = np.random.default_rng(seed)
    U = rng.choice(np.array([-1, 1], np.int8), (OUT, R))
    z = rng.integers(-(2 ** (zbits - 1)), 2 ** (zbits - 1), R)
    return U, z


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def full_rate_latency(dut):
    """Continuous valid + ready: bit-exact, one beat per cycle, read-out LAT cycles after the final beat."""
    await start(dut)
    beats, exp = linear_beats(*rand_linear(50, 1))
    tin, tout = await run(dut, beats, exp, 1.0, 1.0, 0)
    assert all(b - a == 1 for a, b in zip(tin, tin[1:])), "input stalled: II != 1"
    assert tout[0] - tin[-1] == LAT, f"latency {tout[0] - tin[-1]} != {LAT}"
    assert all(b - a == 1 for a, b in zip(tout, tout[1:])), "read-out not one word per cycle"
    dut._log.info(f"NW {NW}: {len(beats)} beats, II 1, latency {LAT}, read-out {NW} cycles")


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def back_to_back_backpressure(dut):
    """Three linears in one stream with valid gaps and a slow reader: s_first must clear, s_ready must lock."""
    await start(dut)
    beats, exp = [], []
    for s in range(3):
        b, e = linear_beats(*rand_linear(20 + 7 * s, 10 + s))
        beats += b
        exp += e
    await run(dut, beats, exp, 0.7, 0.4, 3)


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def corner_widths(dut):
    """Largest |y| per slice: 507 ranks (Qwen3-4B gate per slice) of z = +-(2^29 - 1) with equal signs."""
    await start(dut)
    R, zmax = 507, 2 ** (ZW - 1) - 1
    beats, exp = [], []
    for sign in (1, -1):
        U = np.full((OUT, R), sign, np.int8)
        U[::7] *= -1                                   # some lanes opposite: both extremes in one word
        b, e = linear_beats(U, np.full(R, zmax))
        beats += b
        exp += e
    await run(dut, beats, exp, 1.0, 1.0, 5)
    m = max(abs(v) for w in exp for v in w)
    dut._log.info(f"max |y| = {m} ({m.bit_length() + 1} signed bits of {ACCW})")


@cocotb.test(timeout_time=10, timeout_unit="ms")
async def real_vectors(dut):
    """Real Qwen3-1.7B NanoQuant U with golden z (F16 and F8X): full rank, then one slice's rank range."""
    await start(dut)
    if NW not in REAL:
        dut._log.info(f"no real layer with NW = {NW}, skipped")
        return
    layer = REAL[NW]
    for name in ("F16", "F8X"):
        fmt = G.FORMATS[name]
        toks = Vx.pick_tokens(str(DATA), layer, fmt, n=2)
        case = Vx.real_case(str(DATA), layer, fmt, toks)
        U, R = case["U"], case["U"].shape[1]
        rs = P.slice_ranges(R)[1]
        for t in range(len(toks)):
            beats, exp = linear_beats(U, case["z"][t])
            assert [v for w in exp for v in w] == case["y"][t].tolist()   # test harness agrees with golden y
            await run(dut, beats, exp, 0.9, 0.8, 7 + t)
            beats, exp = linear_beats(U[:, rs], case["z"][t][rs])
            await run(dut, beats, exp, 0.9, 0.8, 17 + t)
        dut._log.info(f"{name} {layer}: tokens {toks}, full R {R} and slice {rs[0]}..{rs[-1]} bit-exact")


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def runtime_sizes(dut):
    """Back-to-back linears with different runtime word counts (s_wlast): the read-out length follows each linear."""
    await start(dut)
    rng = np.random.default_rng(7)
    beats, exp = [], []
    for nw in sorted({NW, max(1, NW // 2), 1, NW}, reverse=True) + [1, NW]:
        R = int(rng.integers(3, 12))
        U = rng.choice(np.array([-1, 1], np.int8), (nw * LANES, R))
        z = rng.integers(-(1 << (ZW - 1)), 1 << (ZW - 1), R)
        b, e = linear_beats(U, z)
        beats += b
        exp += e
    await run(dut, beats, exp, 0.8, 0.6, 9)
