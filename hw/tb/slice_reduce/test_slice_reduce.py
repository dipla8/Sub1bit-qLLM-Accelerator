"""L6 slice_reduce: NS slices' y beats (16 x 40-bit signed partial sums + e_z) -> 32-lane beats of the exact sum.
Each slice presents its beats independently (random gaps). NS from the environment."""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, cycle, first_mismatch, start  # noqa: E402
from bf16tb import pack  # noqa: E402

NS, LANES, YW, OW, EW = int(os.environ.get("NS", "4")), 16, 40, 42, 12
LAT = 3 + NS.bit_length() - 1 + 2       # second beat of a pair -> out: XL + log2(NS) + 2 (slice_reduce.sv header)


async def drive_slices(dut, words, ezs, p_valid, rng, times):
    """words[s][k]: list of LANES ints for slice s, word k. Each slice raises its valid bit independently."""
    nxt = [0] * NS
    pres = [False] * NS
    n = len(words[0])
    ys = [0] * NS
    while min(nxt) < n:
        for s in range(NS):
            if not pres[s] and nxt[s] < n and rng.random() < p_valid:
                pres[s] = True
                ys[s] = pack(words[s][nxt[s]], YW)
        dut.s_valid.value = sum(int(p) << s for s, p in enumerate(pres))
        dut.s_y.value = sum(y << (s * LANES * YW) for s, y in enumerate(ys))
        dut.s_ez.value = sum((ezs[min(nxt[s], n - 1)] & ((1 << EW) - 1)) << (s * EW) for s in range(NS))
        await ReadOnly()
        rdy, c = int(dut.s_ready.value), cycle()
        await RisingEdge(dut.clk)
        took = False
        for s in range(NS):
            if pres[s] and (rdy >> s) & 1:
                pres[s] = False
                nxt[s] += 1
                took = True
        if took:
            times.append(c)
    dut.s_valid.value = 0


async def run(dut, nw, p_valid, p_ready, seed):
    rng = random.Random(seed)
    top = 1 << (YW - 1 if NS <= 4 else OW - 1 - NS.bit_length() + 1)       # the sum of all slices fits OW bits
    words = [[[rng.randrange(-top, top) >> rng.randrange(0, YW) for _ in range(LANES)]
              for _ in range(nw)] for _ in range(NS)]
    for k in range(nw):                                          # edge words: all max, all min
        if k % 5 == 1:
            for s in range(NS):
                words[s][k] = [top - 1] * LANES
        if k % 5 == 2:
            for s in range(NS):
                words[s][k] = [-top] * LANES
    ezs = [e for e in [rng.randrange(-2048, 2048) for _ in range(nw // 2)] for _ in range(2)]       # both beats of a pair: one e_z
    tot = [[sum(words[s][k][l] for s in range(NS)) for l in range(LANES)] for k in range(nw)]
    exp = [(pack(tot[k] + tot[k + 1], OW), ezs[k] & ((1 << EW) - 1)) for k in range(0, nw, 2)]
    tin, tout = [], []
    cocotb.start_soon(drive_slices(dut, words, ezs, p_valid, rng, tin))
    got = await collect(dut, len(exp), lambda d: (d.m_y.value.integer, d.m_ez.value.integer), p_ready,
                        random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    assert err is None, err
    return tin, tout


@cocotb.test(timeout_time=200, timeout_unit="us")
async def full_rate_latency(dut):
    """All slices always valid: bit-exact, exact latency, one beat per cycle in, one pair every 2 cycles out."""
    await start(dut, low=("s_valid", "m_ready"))
    tin, tout = await run(dut, 40, 1.0, 1.0, 1)
    assert all(b - a == 1 for a, b in zip(tin, tin[1:])), "input stalled"
    assert {o - i for i, o in zip(tin[1::2], tout)} == {LAT}, [o - i for i, o in zip(tin[1::2], tout)]


@cocotb.test(timeout_time=200, timeout_unit="us")
async def skewed_slices(dut):
    """Slices arrive at different times; slow consumers, down to one that lets every FIFO fill up."""
    await start(dut, low=("s_valid", "m_ready"))
    for i, (p_valid, p_ready) in enumerate(((0.3, 0.5), (0.05, 1.0), (1.0, 0.03), (0.1, 0.9))):
        await run(dut, 120, p_valid, p_ready, 2 + i)
