"""L4 kv_cache: the int8 KV cache in DDR. Each (position, layer) appends the token's K/V (words arriving in any order,
at any time) and streams every head's tokens 0..pos into the attention unit with the right scale on each word.
Positions cross the 16-token block boundaries (scale words); a preloaded image (golden/images.kv_image, the layout
the L7 test writes) reads back the same way."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import start  # noqa: E402
import images  # noqa: E402

HPC, NL, PMAX, BASE = 2, 2, 64, 1024
LOW = ("ld", "l_start", "n_valid", "a_valid", "s_ready")


def rand_token(rng):
    k = rng.integers(-127, 128, 128)
    v = rng.integers(-127, 128, 128)
    return k, int(rng.integers(1, 0x7F00)), v, int(rng.integers(1, 0x7F00))


async def push_new(dut, toks, rng):
    """toks[j] = (k, ks, v, vs) for local head j: its 4 words in random order with random gaps."""
    items = []
    for j, (k, ks, v, vs) in enumerate(toks):
        words, _ = images.kv_token_words(k, ks, v, vs)
        for i, w in enumerate(words):
            items.append((j, i >> 1, i & 1, w, vs if i >= 2 else ks))
    rng.shuffle(items)
    for j, isv, w, data, sc in items:
        for _ in range(int(rng.integers(0, 12))):
            await RisingEdge(dut.clk)
        dut.n_head.value, dut.n_isv.value, dut.n_w.value = j, isv, w
        dut.n_data.value, dut.n_scale.value, dut.n_valid.value = data, sc, 1
        await RisingEdge(dut.clk)
        dut.n_valid.value = 0


async def stream(dut, j, n_words, p_ready, rng):
    dut.a_head.value, dut.a_valid.value = j, 1
    for _ in range(5000):
        await ReadOnly()
        ok = int(dut.a_ready.value)
        await RisingEdge(dut.clk)
        if ok:
            break
    else:
        raise AssertionError(f"head {j}: a_ready never came")
    dut.a_valid.value = 0
    out, limit = [], 200 + int(20 * n_words / p_ready)
    while len(out) < n_words:
        limit -= 1
        assert limit > 0, f"head {j}: only {len(out)} of {n_words} words streamed"
        go = rng.random() < p_ready
        dut.s_ready.value = int(go)
        await ReadOnly()
        if go and int(dut.s_valid.value):
            out.append((dut.s_data.value.integer, int(dut.s_scale.value), int(dut.s_last.value)))
        await RisingEdge(dut.clk)
    dut.s_ready.value = 0
    return out


def expected(tokens):
    out = []
    for t, (k, ks, v, vs) in enumerate(tokens):
        words, _ = images.kv_token_words(k, ks, v, vs)
        out += [(w, vs if i >= 2 else ks, int(t == len(tokens) - 1 and i == 3)) for i, w in enumerate(words)]
    return out


async def run_positions(dut, caches, positions, rng, p_ready):
    """caches[slot][j] = list of tokens; runs every slot at each position and checks both heads' streams."""
    for pos in positions:
        for slot in range(NL):
            dut.layer.value, dut.pos.value, dut.l_start.value = slot, pos, 1
            await RisingEdge(dut.clk)
            dut.l_start.value = 0
            toks = [rand_token(rng) for _ in range(HPC)]
            for j in range(HPC):
                caches[slot][j].append(toks[j])
            cocotb.start_soon(push_new(dut, toks, rng))
            for j in range(HPC):
                exp = expected(caches[slot][j])
                got = await stream(dut, j, len(exp), p_ready, random.Random(int(rng.integers(1 << 30))))
                bad = next((i for i, (g, e) in enumerate(zip(got, exp)) if g != e), None)
                assert bad is None, (f"pos {pos} slot {slot} head {j}: word {bad} (token {bad // 4}) "
                                     f"scale/last got {got[bad][1:]} expected {exp[bad][1:]}, data equal: "
                                     f"{got[bad][0] == exp[bad][0]}")
            for _ in range(2000):
                await ReadOnly()
                if int(dut.idle.value) and int(dut.a_ready.value):
                    break
                await RisingEdge(dut.clk)
            else:
                raise AssertionError(f"pos {pos}: kv_cache not idle 2000 cycles after the last stream")
            await RisingEdge(dut.clk)


@cocotb.test()
async def append_and_stream(dut):
    """Positions 0..40 from an empty cache, two slots, both heads; random consumer stalls."""
    await start(dut, LOW)
    rng = np.random.default_rng(1)
    caches = [[[] for _ in range(HPC)] for _ in range(NL)]
    await run_positions(dut, caches, range(41), rng, 0.8)
    assert int(dut.st_wr.value) == 41 * NL * HPC * 5, "4 data words + 1 scale word per head and token"


@cocotb.test()
async def preloaded_image(dut):
    """Tokens 0..33 of both slots loaded as an image (images.kv_image), then positions 34..36 run through the unit."""
    await start(dut, LOW)
    rng = np.random.default_rng(2)
    caches = [[[rand_token(rng) for _ in range(34)] for _ in range(HPC)] for _ in range(NL)]
    gold = []
    for slot in range(NL):
        g = {"k": [], "ks": [], "v": [], "vs": []}
        for j in range(HPC):
            g["k"].append(np.stack([t[0] for t in caches[slot][j]]))
            g["ks"].append(np.array([t[1] for t in caches[slot][j]], np.uint16))
            g["v"].append(np.stack([t[2] for t in caches[slot][j]]))
            g["vs"].append(np.array([t[3] for t in caches[slot][j]], np.uint16))
        gold.append(g)
    os.makedirs(os.environ["IMGDIR"], exist_ok=True)
    images.write_hex(Path(os.environ["IMGDIR"]) / "ddr0.hex", images.kv_image(gold, 0, 34, PMAX, BASE))
    dut.ld.value = 1
    await RisingEdge(dut.clk)
    dut.ld.value = 0
    await run_positions(dut, caches, range(34, 37), rng, 1.0)
