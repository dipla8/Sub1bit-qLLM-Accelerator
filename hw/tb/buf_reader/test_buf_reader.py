"""buf_reader on the RAM it reads in decoder_layer: bram_sdp at the depth of s_post for 28 layers (5 banks, the last one
short) or a plain RAM (RL=1). Every word of the memory is read back, requests cross the bank borders, the consumer
stalls at random, and a consumer that is always ready must get one word per cycle."""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, start  # noqa: E402

DEPTH, RL = 17920, int(os.environ.get("RL", "3"))
word = lambda a: (a * 0x9E3779B97F4A7C15 + 1) & (2 ** 64 - 1)  # noqa: E731


async def fill(dut):
    for a in range(DEPTH):
        dut.we.value, dut.wa.value, dut.wd.value = 1, a, word(a)
        await RisingEdge(dut.clk)
    dut.we.value = 0


async def read(dut, base, n, p, rng, times=None):
    dut.st_valid.value, dut.st_base.value, dut.st_len.value = 1, base, n
    while True:
        await RisingEdge(dut.clk)
        if int(dut.st_ready.value):
            break
    dut.st_valid.value = 0
    got = await collect(dut, n, lambda d: (int(d.m_data.value), int(d.m_last.value)), p, rng, times, "m_valid", "m_ready")
    want = [(word(base + i), int(i == n - 1)) for i in range(n)]
    bad = [i for i in range(n) if got[i] != want[i]]
    assert not bad, f"request {base}+{n}: {len(bad)} words differ, first at address {base + bad[0]}"


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def whole_memory_full_rate(dut):
    await start(dut, ("we", "st_valid", "m_ready"))
    await fill(dut)
    for layer in range(DEPTH // 640):                   # as decoder_layer reads s_post: 640 words per layer
        t = []
        await read(dut, 640 * layer, 640, 1.0, None, t)
        assert t[-1] - t[0] == 639, f"layer {layer}: 640 words in {t[-1] - t[0] + 1} cycles"


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def random_requests_and_stalls(dut):
    await start(dut, ("we", "st_valid", "m_ready"))
    await fill(dut)
    rng = random.Random(3)
    reqs = [(b - rng.randrange(1, 30), rng.randrange(31, 90)) for b in (4096, 8192, 12288, 16384)]      # bank borders
    reqs += [(DEPTH - 1, 1), (DEPTH - 7, 7), (0, 1)]
    reqs += [(rng.randrange(DEPTH - 200), rng.randrange(1, 200)) for _ in range(60)]
    for base, n in reqs:
        await read(dut, base, n, rng.choice((0.1, 0.5, 0.9, 1.0)), rng)
