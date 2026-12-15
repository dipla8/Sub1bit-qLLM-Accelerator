"""O1 stream_topk vs a reference sort (score descending, idx ascending), K from env (64, or 1 = streaming argmax)."""
import os
import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, drive, first_mismatch, start  # noqa: E402

K = int(os.environ.get("K", "64"))
SW, IW = 38, 18
SMASK, IMASK = (1 << SW) - 1, (1 << IW) - 1
LAT = 1


def beats_of(items):
    return [dict(s_score=s & SMASK, s_idx=i, s_last=int(n == len(items) - 1)) for n, (s, i) in enumerate(items)]


def expect(items):
    top = sorted(items, key=lambda e: (-e[0], e[1]))[:K]
    out = [(s, i, 1, int(n == K - 1)) for n, (s, i) in enumerate(top)]
    return out + [(None, None, 0, int(n == K - 1)) for n in range(len(top), K)]


def read(dut):
    ok = int(dut.m_ok.value)
    return (dut.m_score.value.signed_integer if ok else None, dut.m_idx.value.integer if ok else None, ok,
            int(dut.m_last.value))


async def run(dut, sets, p_valid, p_ready, seed):
    beats, exp = [], []
    for items in sets:
        beats += beats_of(items)
        exp += expect(items)
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), read, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    assert err is None, err
    return tin, tout


def rand_set(rng, n, span):
    """n items with heavy score ties (scores from a small span) and unique, shuffled indices."""
    idx = rng.sample(range(1 << IW), n)
    return [(rng.randint(-span, span), i) for i in idx]


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def full_rate_latency(dut):
    """3 sets of 600 items back to back: II = 1 inside a set, read-out K cycles, best entry LAT after s_last."""
    await start(dut)
    rng = random.Random(1)
    sets = [rand_set(rng, 600, 40), rand_set(rng, 600, 1 << 30), rand_set(rng, 600, 3)]
    tin, tout = await run(dut, sets, 1.0, 1.0, 0)
    for s in range(3):
        i = tin[s * 600:(s + 1) * 600]
        o = tout[s * K:(s + 1) * K]
        assert all(b - a == 1 for a, b in zip(i, i[1:])), "input stalled inside a set: II != 1"
        assert o[0] - i[-1] == LAT, f"latency {o[0] - i[-1]} != {LAT}"
        assert all(b - a == 1 for a, b in zip(o, o[1:])), "read-out not one entry per cycle"
    dut._log.info(f"K {K}: II 1, latency {LAT}, read-out {K} cycles, ties ordered by index")


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def merge_four_slices(dut):
    """The global merge: four slices' top-K lists (disjoint index ranges, tied scores across slices), shuffled."""
    await start(dut)
    rng = random.Random(2)
    lists = []
    for sl in range(4):
        items = [(rng.randint(-50, 50), sl * 40000 + rng.randrange(40000)) for _ in range(300)]
        items = list({i: (s, i) for s, i in items}.values())
        lists += sorted(items, key=lambda e: (-e[0], e[1]))[:K]
    rng.shuffle(lists)
    await run(dut, [lists], 1.0, 1.0, 3)


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def backpressure_and_short_sets(dut):
    """Random gaps and a slow reader; a set with fewer than K items (unfilled entries flagged m_ok = 0); extremes."""
    await start(dut)
    rng = random.Random(3)
    ext = [(-(1 << (SW - 1)), 7), ((1 << (SW - 1)) - 1, 9), ((1 << (SW - 1)) - 1, 3), (0, 0), (-1, IMASK)]
    sets = [rand_set(rng, 300, 1000), ext + rand_set(rng, max(0, K // 2 - 5), 5), ext * 1 + rand_set(rng, 200, 1 << 36)]
    await run(dut, sets, 0.6, 0.4, 5)
