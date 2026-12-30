"""U1 sign_addtree vs the golden model: V words -> z = V . qw, U words -> y = U . z, 16 outputs at a time.
Format from env FMT (F16 | F8X)."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, cycle, drive, first_mismatch, start  # noqa: E402
import lowrank_golden as G  # noqa: E402
import packer as P  # noqa: E402
import vectors as Vx  # noqa: E402

FMT = os.environ.get("FMT", "F16")
fmt = G.FORMATS[FMT]
LANES, GL, ZW, YW, FD = 512, 32, 30, 40, 16
NG = LANES // GL
HW = ZW - fmt.xw                  # high bits of a z value
SHW = 1 if fmt.dz == 0 else 4
QMAX = 2 ** (fmt.xw - 1) - 1
LATZ, LATY = (13, 9) if fmt.dz == 0 else (14, 10)        # sign_addtree.sv header
LOW = ("s_valid", "y_ready")


def v_beats(q, sh, vrow):
    """The words of one V row."""
    nw = len(q) // LANES
    return [dict(s_u=0, s_last=int(w == nw - 1), s_sign=P.signs_to_int(vrow[w * LANES:(w + 1) * LANES]),
                 s_x=P.lanes_to_int(q[w * LANES:(w + 1) * LANES], fmt.xw), s_zh=random.getrandbits(GL * HW),
                 s_sh=0 if fmt.dz == 0 else P.ulanes_to_int(sh[w * NG:(w + 1) * NG], SHW)) for w in range(nw)]


def u_beats(z, urows):
    """The words of NG rows of U (NG, R) over the z values z (R,): low bits on every group's lanes, high bits once."""
    R = len(z)
    C = -(-R // GL)
    zp = np.zeros(C * GL, np.int64)
    zp[:R] = z
    up = np.random.default_rng(R).choice([-1, 1], (NG, C * GL))      # padding signs: any
    up[:, :R] = urows
    return [dict(s_u=1, s_last=int(c == C - 1), s_sign=P.signs_to_int(up[:, c * GL:(c + 1) * GL].reshape(-1)),
                 s_x=P.ulanes_to_int(np.tile(zp[c * GL:(c + 1) * GL] & ((1 << fmt.xw) - 1), NG), fmt.xw), s_sh=0,
                 s_zh=P.lanes_to_int(zp[c * GL:(c + 1) * GL] >> fmt.xw, HW))
            for c in range(C)]


async def watch_z(dut, out, times):
    while True:
        await ReadOnly()
        if int(dut.z_valid.value):
            out.append(dut.z.value.signed_integer)
            times.append(cycle())
        await RisingEdge(dut.clk)


async def run(dut, beats, zexp, yexp, p_valid, p_ready, seed):
    tin, tout, zs, tz = [], [], [], []
    mon = cocotb.start_soon(watch_z(dut, zs, tz))
    drv = cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(yexp), lambda d: d.y.value.integer, p_ready, random.Random(seed + 1), tout,
                        valid="y_valid", ready="y_ready")
    await drv
    for _ in range(LATZ + 2):
        await RisingEdge(dut.clk)
    mon.kill()
    for err in (first_mismatch(zs, zexp), first_mismatch(got, yexp)):
        assert err is None, err
    return tin, tz, tout


def mixed(case, t, rows, steps, rng):
    """V rows `rows` and U steps `steps` of one token, V and U interleaved at random (row by row)."""
    q, sh = case["q"][t], case["sh"][t]
    items = [("v", k) for k in rows] + [("u", b) for b in steps]
    rng.shuffle(items)
    beats, ze, ye = [], [], []
    for kind, i in items:
        if kind == "v":
            beats += v_beats(q, sh, case["V"][i])
            ze.append(int(case["z"][t, i]))
        else:
            beats += u_beats(case["z"][t], case["U"][NG * i:NG * (i + 1)])
            ye.append(P.lanes_to_int(case["y"][t, NG * i:NG * (i + 1)], YW))
    return beats, ze, ye


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def full_rate_latency(dut):
    """Continuous valid + ready, V and U rows mixed: bit-exact, one word per cycle, exact latencies."""
    await start(dut, LOW)
    case = Vx.random_case(2048, 1024, 376, fmt, T=1, seed=11)
    beats, ze, ye = mixed(case, 0, range(60), range(40), random.Random(1))
    tin, tz, ty = await run(dut, beats, ze, ye, 1.0, 1.0, 0)
    assert all(b - a == 1 for a, b in zip(tin, tin[1:])), "input stalled: II != 1"
    for u, times, lat in ((0, tz, LATZ), (1, ty, LATY)):
        ends = [c for c, b in zip(tin, beats) if b["s_last"] and b["s_u"] == u]
        got = {o - i for i, o in zip(ends, times)}
        assert got == {lat}, f"{'zy'[u]} latency {got} != {lat}"


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def random_backpressure(dut):
    """Random gaps, a slow consumer, rank counts with 1 to 32 used lanes in the last word."""
    await start(dut, LOW)
    for R, p_ready in ((160, 0.3), (33, 0.05), (107, 0.9), (64, 0.1)):
        case = Vx.random_case(1024, 512, R, fmt, T=1, seed=R)
        await run(dut, *mixed(case, 0, range(20), range(32), random.Random(R)), 0.7, p_ready, R)


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def y_fifo_full(dut):
    """Short U rows at full rate into a consumer that almost never takes: s_ready must stall U words, nothing is lost."""
    await start(dut, LOW)
    case = Vx.random_case(512, 1024, 40, fmt, T=1, seed=13)
    beats, ze, ye = mixed(case, 0, range(8), range(64), random.Random(2))
    tin, _, _ = await run(dut, beats, ze, ye, 1.0, 0.05, 6)
    stalls = sum(b - a - 1 for a, b in zip(tin, tin[1:]))
    assert stalls > 300, f"only {stalls} stall cycles: the FIFO never filled, the test proves nothing"


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def corner_widths(dut):
    """Largest |z| (19 words of +-QMAX at the largest shift, Qwen3-4B down_proj) and largest |y| (512 ranks of max |z|)."""
    await start(dut, LOW)
    nw, dz, sg = 19, fmt.dz, np.ones(LANES, int)
    beats, ze, ye = [], [], []
    for s in (1, -1):
        beats += v_beats([QMAX] * LANES * nw, [dz] * NG * nw, np.tile(s * sg, nw))
        ze.append(s * nw * LANES * QMAX << dz)
    zmax = 2 ** (ZW - 1) - 1
    assert abs(ze[0]) <= zmax, "test itself exceeds ZW"
    for zv in (zmax, -zmax):
        for s in (1, -1):
            beats += u_beats(np.full(512, zv), np.full((NG, 512), s))
            ye.append(P.lanes_to_int([512 * s * zv] * NG, YW))
    await run(dut, beats, ze, ye, 1.0, 1.0, 7)
