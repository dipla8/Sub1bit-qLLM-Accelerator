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
OCN = int(os.environ.get("OCN", "0"))
LOW = ("rq0_valid", "rq1_valid", "rd0_ready", "rd1_ready", "wr_valid", "m_ready", "ld", "ws_en", "ws_load")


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


async def stream(dut, blob, n, p_ready, rng, skip=0, times=None):
    """Take n records and check them against the endless loop over the blob, from record `skip` on."""
    out, t0 = [], cycle()
    while len(out) < n:
        assert cycle() - t0 < 2000 + 10 * n, f"timeout after {len(out)} of {n} records"
        go = rng.random() < p_ready
        dut.m_ready.value = int(go)
        await ReadOnly()
        if go and int(dut.m_valid.value):
            out.append(dut.m_data.value.integer)
            if times is not None:
                times.append(cycle())
        await RisingEdge(dut.clk)
    dut.m_ready.value = 0
    bad = [i for i in range(n) if out[i] != blob[(skip + i) % NWORDS]]
    assert not bad, f"stream data: {len(bad)} of {n} records differ, first {bad[0]}"


@cocotb.test()
async def weight_stream(dut):
    """The streamer loops over its NWORDS records forever, at the DDR rate (x OCN / (OCN - 1) with every OCN-th word
    on chip) when the consumer keeps up, and loses nothing behind a slow consumer."""
    await start(dut, LOW)
    rng = random.Random(3)
    blob = rand_words(rng, NWORDS)
    await load(dut, dict(enumerate(images.split_blob(blob, OCN))))
    dut.ws_load.value = 1
    await RisingEdge(dut.clk)
    dut.ws_en.value = 1
    tt, n = [], 4 * NWORDS + 500
    await stream(dut, blob, n, 1.0, rng, times=tt)
    rate, exp = (n - 1 - 300) / (tt[-1] - tt[300]), min(1.0, RATE * NWORDS / (NWORDS - (NWORDS // OCN if OCN else 0)))
    assert abs(rate - exp) < 0.005, f"stream rate {rate:.4f} != {exp:.4f}"
    dut._log.info(f"OCN {OCN}: {rate:.4f} words per cycle from a {RATE} words per cycle DDR")
    await stream(dut, blob, NWORDS, 0.4, rng, skip=n)


@cocotb.test()
async def restart(dut):
    """A stop in mid-stream (ws_en low, as between two kernel runs), then a new run: it starts at record 0. The second
    run doesn't load, so the on-chip words must have survived: their DDR copy is overwritten before it."""
    await start(dut, LOW)
    rng = random.Random(4)
    blob = rand_words(rng, NWORDS)
    img = images.split_blob(blob, OCN)
    for run, (n, p) in enumerate(((1500, 0.7), (777, 1.0), (2 * NWORDS + 3, 0.9))):
        if run == 1 and OCN:
            img[NWORDS - NWORDS // OCN:] = rand_words(rng, NWORDS // OCN)
        await load(dut, dict(enumerate(img)))
        dut.ws_load.value = int(run == 0)
        await RisingEdge(dut.clk)
        dut.ws_en.value = 1
        await stream(dut, blob, n, p, rng)
        dut.ws_en.value = 0                                 # accel_axi: streamer in reset, then K_FLUSH waits until
        for _ in range(500):                                # the bursts in flight (at most FD = 256 words) are back
            await RisingEdge(dut.clk)
