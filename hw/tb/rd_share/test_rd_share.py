"""O5 rd_share: 3 readers on one read port. The testbench plays the readers and the DDR port: every reader must get
exactly the words of its own requests, in order, under random stalls on every handshake; a request must hold still
until it is taken; and with nobody stalling, back-to-back requests return one word per cycle."""
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import cycle, start  # noqa: E402

N, AW = 3, 20
LOW = ("s_rq_valid", "s_rd_ready", "m_rq_ready", "m_rd_valid")


def word(a):                                                # the memory's content: a different word per address
    return (a * 0x9E3779B97F4A7C15 + 1) % (1 << 512)


async def run(dut, reqs, p, seed, limit=200000):
    """reqs[i]: reader i's (address, length) list; p: probability of each ready / valid per cycle.
    Returns the readers' words, the cycles they arrived in and the order the requests left in."""
    rng = random.Random(seed)
    qi, qv, out, times = [0] * N, [False] * N, [[] for _ in range(N)], []
    want = [sum(n for _, n in r) for r in reqs]
    ddr, dv, order, held = [], False, [], None              # words still to return, m_rd_valid, port requests
    t0 = cycle()
    while [len(o) for o in out] != want:
        adr = ln = 0
        for i in range(N):
            qv[i] = qv[i] or (qi[i] < len(reqs[i]) and rng.random() < p)
            if qv[i]:
                adr |= reqs[i][qi[i]][0] << (AW * i)
                ln |= reqs[i][qi[i]][1] << (16 * i)
        dv = dv or (bool(ddr) and rng.random() < p)
        srdy, mrdy = [rng.random() < p for _ in range(N)], rng.random() < p
        dut.s_rq_valid.value = sum(int(v) << i for i, v in enumerate(qv))
        dut.s_rq_addr.value, dut.s_rq_len.value = adr, ln
        dut.s_rd_ready.value, dut.m_rq_ready.value = sum(int(r) << i for i, r in enumerate(srdy)), int(mrdy)
        dut.m_rd_valid.value, dut.m_rd_data.value = int(dv), word(ddr[0]) if dv else 0
        await ReadOnly()
        got = int(dut.s_rd_valid.value)
        assert bin(got).count("1") <= int(dv), f"s_rd_valid {got:03b}"
        taken = dv and int(dut.m_rd_ready.value)
        hit = [i for i in range(N) if got >> i & 1 and srdy[i]]
        assert bool(taken) == bool(hit), "a word left the port without reaching a reader (or the reverse)"
        for i in hit:
            out[i].append(int(dut.s_rd_data.value))
            times.append(cycle())
        acc = int(dut.s_rq_ready.value)
        for i in range(N):
            if qv[i] and acc >> i & 1:
                qv[i], qi[i] = False, qi[i] + 1
        if taken:
            ddr.pop(0)
            dv = False
        if int(dut.m_rq_valid.value):
            rq = (int(dut.m_rq_addr.value), int(dut.m_rq_len.value))
            assert held in (None, rq), "the request changed before it was taken"
            held = None if mrdy else rq
            if mrdy:
                order.append(rq)
                ddr += [rq[0] + k for k in range(rq[1])]
        else:
            assert held is None, "the request was withdrawn"
        await RisingEdge(dut.clk)
        assert cycle() - t0 < limit, f"timeout: {[len(o) for o in out]} of {want} words"
    return out, times, order


def expect(reqs):
    return [[word(a + k) for a, n in r for k in range(n)] for r in reqs]


@cocotb.test()
async def random_requests(dut):
    await start(dut, LOW)
    for seed, p in ((1, 0.5), (2, 0.9), (3, 0.2)):
        rng = random.Random(seed)
        reqs = [[(rng.randrange(0, 1 << 19), rng.choice((1, 2, 4, 33, 64, 100))) for _ in range(40)] for _ in range(N)]
        out, _, order = await run(dut, reqs, p, seed + 10)
        assert out == expect(reqs), f"p = {p}: reader data"
        assert sorted(order) == sorted(r for q in reqs for r in q), f"p = {p}: port requests"


@cocotb.test()
async def full_rate(dut):
    """The lm_head's pattern: 6 groups of 1025 words, then 64 candidate rows of 33: no idle cycle in either."""
    await start(dut, LOW)
    reqs = [[], [(1025 * g, 1025) for g in range(6)], []]
    out, t, _ = await run(dut, reqs, 1.0, 1)
    assert out == expect(reqs) and t[-1] - t[0] + 1 == 6 * 1025, f"{t[-1] - t[0] + 1 - 6 * 1025} idle cycles (int4)"
    reqs = [[], [], [(7000 + 33 * (7 * i % 64), 33) for i in range(64)]]
    out, t, _ = await run(dut, reqs, 1.0, 1)
    assert out == expect(reqs) and t[-1] - t[0] + 1 == 64 * 33, f"{t[-1] - t[0] + 1 - 64 * 33} idle cycles (int8)"
