"""M1 ddr_model and M2 weight_streamer: data and order per port, read latency, the bandwidth cap and its sharing,
byte-strobed writes, and the weight stream looping over its blob at the DDR rate."""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import cycle, start  # noqa: E402
import images  # noqa: E402

LAT, RATE, NWORDS = 40, 0.755, 1000
LOW = ("rq0_valid", "rq1_valid", "rd0_ready", "rd1_ready", "wr_valid", "m_ready", "ld", "ws_en")


def rand_words(rng, n):
    return [rng.getrandbits(512) for _ in range(n)]


async def load(dut, img):
    os.makedirs(os.environ["IMGDIR"], exist_ok=True)
    images.write_hex(Path(os.environ["IMGDIR"]) / "ddr0.hex", img)
    dut.ld.value = 1
    await RisingEdge(dut.clk)
    dut.ld.value = 0
    await RisingEdge(dut.clk)


async def requests(dut, p, reqs, rng, times=None):
    v, r = getattr(dut, f"rq{p}_valid"), getattr(dut, f"rq{p}_ready")
    for a, n in reqs:
        while rng.random() < 0.3:
            await RisingEdge(dut.clk)
        getattr(dut, f"rq{p}_addr").value = a
        getattr(dut, f"rq{p}_len").value = n
        v.value = 1
        while True:
            await ReadOnly()
            ok = int(r.value)
            c = cycle()
            await RisingEdge(dut.clk)
            if ok:
                if times is not None:
                    times.append(c)
                break
        v.value = 0


async def receive(dut, p, n, p_ready, rng, times=None):
    v, r, d = getattr(dut, f"rd{p}_valid"), getattr(dut, f"rd{p}_ready"), getattr(dut, f"rd{p}_data")
    out = []
    while len(out) < n:
        go = rng.random() < p_ready
        r.value = int(go)
        await ReadOnly()
        if go and int(v.value):
            out.append(d.value.integer)
            if times is not None:
                times.append(cycle())
        await RisingEdge(dut.clk)
    r.value = 0
    return out


@cocotb.test()
async def latency_and_rate(dut):
    """One long burst: first word LAT + 2 cycles after the request is accepted, then RATE words per cycle."""
    await start(dut, LOW)
    rng = random.Random(1)
    mem = rand_words(rng, 4096)
    await load(dut, dict(enumerate(mem)))
    for _ in range(10):
        await RisingEdge(dut.clk)
    tq, tr = [], []
    cocotb.start_soon(requests(dut, 0, [(100, 3000)], random.Random(0), tq))
    got = await receive(dut, 0, 3000, 1.0, rng, tr)
    assert got == mem[100:3100], "burst data"
    assert tr[0] - tq[0] == LAT + 2, f"latency {tr[0] - tq[0]} != {LAT + 2}"
    rate = (len(tr) - 1) / (tr[-1] - tr[0])
    assert abs(rate - RATE) < 0.003, f"rate {rate:.4f} != {RATE}"
    assert int(dut.st_rd.value) & 0xFFFFFFFF == 3000


@cocotb.test()
async def ports_and_writes(dut):
    """Random bursts on two ports with a slow consumer on one: each port's data in order; the two share the bandwidth
    equally when both are busy; then byte-strobed writes read back."""
    await start(dut, LOW)
    rng = random.Random(2)
    mem = rand_words(rng, 4096)
    await load(dut, dict(enumerate(mem)))
    reqs = [[(rng.randrange(0, 4000), rng.randrange(1, 97)) for _ in range(60)] for _ in range(2)]
    exp = [[mem[a + i] for a, n in rq for i in range(n)] for rq in reqs]
    for p in range(2):
        cocotb.start_soon(requests(dut, p, reqs[p], random.Random(10 + p)))
    t0, t1 = [], []
    r1 = cocotb.start_soon(receive(dut, 1, len(exp[1]), 0.5, random.Random(5), t1))
    got0 = await receive(dut, 0, len(exp[0]), 1.0, random.Random(4), t0)
    got1 = await r1
    assert got0 == exp[0] and got1 == exp[1], "port data"

    # two saturating ports: equal share
    t0, t1 = [], []
    cocotb.start_soon(requests(dut, 0, [(0, 2000)], random.Random(0)))
    cocotb.start_soon(requests(dut, 1, [(2000, 2000)], random.Random(0)))
    r1 = cocotb.start_soon(receive(dut, 1, 2000, 1.0, random.Random(6), t1))
    g0 = await receive(dut, 0, 2000, 1.0, random.Random(7), t0)
    g1 = await r1
    assert g0 == mem[:2000] and g1 == mem[2000:4000]
    share = sum(1 for t in t0 if t <= t1[1000]) / 1000
    assert 0.95 < share < 1.05, f"port 0 got {share:.3f} of port 1's words"

    # writes with byte strobes, then read back
    model = {}
    for i in range(200):
        a = 8192 + rng.randrange(0, 64)
        data, strb = rng.getrandbits(512), rng.getrandbits(64)
        old = model.get(a, 0)
        mask = sum(0xFF << (8 * b) for b in range(64) if strb >> b & 1)
        model[a] = (old & ~mask) | (data & mask)
        dut.wr_addr.value, dut.wr_data.value, dut.wr_strb.value, dut.wr_valid.value = a, data, strb, 1
        while True:
            await ReadOnly()
            ok = int(dut.wr_ready.value)
            await RisingEdge(dut.clk)
            if ok:
                break
    dut.wr_valid.value = 0
    cocotb.start_soon(requests(dut, 0, [(8192, 64)], random.Random(0)))
    got = await receive(dut, 0, 64, 1.0, rng)
    assert got == [model.get(8192 + i, 0) for i in range(64)], "strobed writes"
    assert int(dut.st_wr.value) == 200


@cocotb.test()
async def weight_stream(dut):
    """The streamer loops over its NWORDS-word blob forever, at the DDR rate when the consumer keeps up, and loses
    nothing behind a slow consumer."""
    await start(dut, LOW)
    rng = random.Random(3)
    blob = rand_words(rng, NWORDS)
    await load(dut, dict(enumerate(blob)))
    dut.ws_en.value = 1
    out, tt = [], []
    n = int(2.5 * NWORDS)
    while len(out) < n:
        dut.m_ready.value = 1
        await ReadOnly()
        if int(dut.m_valid.value):
            out.append(dut.m_data.value.integer)
            tt.append(cycle())
        await RisingEdge(dut.clk)
    assert out == [blob[i % NWORDS] for i in range(n)], "stream data"
    rate = (n - 1 - 300) / (tt[-1] - tt[300])
    assert abs(rate - RATE) < 0.005, f"stream rate {rate:.4f} != {RATE}"
    out = []
    while len(out) < NWORDS:
        go = rng.random() < 0.4
        dut.m_ready.value = int(go)
        await ReadOnly()
        if go and int(dut.m_valid.value):
            out.append(dut.m_data.value.integer)
        await RisingEdge(dut.clk)
    assert out == [blob[(n + i) % NWORDS] for i in range(NWORDS)], "stream data behind a slow consumer"
