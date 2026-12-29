"""B1 axi_bridge against an AXI4 memory with random stalls: read data and order per port, bursts of at most 64 beats
inside one 4 KB page, never more beats requested than the return FIFO has room for, strobed writes, wr_quiet."""
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

NR = int(os.environ.get("NR", "3"))
WAW, RFD = 58, 128
M512 = (1 << 512) - 1


def word(a):
    """The content of word a: different for every address."""
    return (a * 0x9E3779B97F4A7C15F39CC0605CEDC8341082276BF3A27251F86C6A11D0C18E95 + a) & M512


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    for s in ("rst_n", "rq_valid", "rd_ready", "wr_valid", "m_axi_arready", "m_axi_rvalid", "m_axi_awready",
              "m_axi_wready", "m_axi_bvalid", "m_axi_rresp", "m_axi_bresp", "m_axi_bid", "m_axi_rlast"):
        getattr(dut, s).value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1


async def run_reads(dut, reqs, p_ar, p_r, p_rd, seed):
    """reqs[p] = [(word address, length), ...]; returns the cycles taken."""
    rng = random.Random(seed)
    want = [[a + i for a, n in reqs[p] for i in range(n)] for p in range(NR)]
    got, qi = [0] * NR, [0] * NR
    out = [0] * NR                       # beats requested and not yet taken by the core
    bursts = [[] for _ in range(NR)]     # per ID, in order: [next address, beats left]
    bts, r = [0] * NR, None
    cyc = 0
    while any(got[p] < len(want[p]) for p in range(NR)):
        rqv = [qi[p] < len(reqs[p]) and rng.random() < 0.8 for p in range(NR)]
        rdr = [rng.random() < p_rd for _ in range(NR)]
        dut.rq_valid.value = sum(v << p for p, v in enumerate(rqv))
        dut.rq_addr.value = sum((reqs[p][qi[p]][0] if rqv[p] else 0) << (WAW * p) for p in range(NR))
        dut.rq_len.value = sum((reqs[p][qi[p]][1] if rqv[p] else 0) << (16 * p) for p in range(NR))
        dut.rd_ready.value = sum(v << p for p, v in enumerate(rdr))
        arr = rng.random() < p_ar
        dut.m_axi_arready.value = int(arr)
        live = [p for p in range(NR) if bursts[p]]
        r = rng.choice(live) if live and rng.random() < p_r else None      # beats of different IDs interleave
        dut.m_axi_rvalid.value = int(r is not None)
        if r is not None:
            a, n = bursts[r][0]
            dut.m_axi_rid.value, dut.m_axi_rdata.value, dut.m_axi_rlast.value = r, word(a), int(n == 1)
        await ReadOnly()
        assert dut.m_axi_rready.value == 1
        rq = dut.rq_ready.value.integer
        rv = dut.rd_valid.value.integer
        if rv:
            data = dut.rd_data.value.integer
        for p in range(NR):
            if rqv[p] and rq >> p & 1:
                qi[p] += 1
            if rdr[p] and rv >> p & 1:
                assert got[p] < len(want[p]), f"port {p}: extra word"
                assert (data >> (512 * p)) & M512 == word(want[p][got[p]]), f"port {p}: word {got[p]} wrong"
                got[p] += 1
                out[p] -= 1
        new = None
        if arr and dut.m_axi_arvalid.value == 1:
            a, n, i = dut.m_axi_araddr.value.integer, dut.m_axi_arlen.value.integer + 1, dut.m_axi_arid.value.integer
            assert a % 64 == 0 and n <= 64 and a // 4096 == (a + 64 * n - 1) // 4096, f"burst {a:#x} x {n}"
            assert dut.m_axi_arsize.value == 6 and dut.m_axi_arburst.value == 1
            new = (i, a // 64, n)
            bts[i] += 1
            out[i] += n
            assert out[i] <= RFD, f"port {i}: {out[i]} beats requested, FIFO has {RFD}"
        await RisingEdge(dut.clk)
        cyc += 1
        if r is not None:
            bursts[r][0][0] += 1
            bursts[r][0][1] -= 1
            if bursts[r][0][1] == 0:
                bursts[r].pop(0)
        if new:
            bursts[new[0]].append([new[1], new[2]])
        assert cyc < 200000, "deadlock"
    dut.rq_valid.value = 0
    dut.m_axi_rvalid.value = 0
    dut.rd_ready.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    await ReadOnly()
    assert dut.rd_idle.value == (1 << NR) - 1 and dut.m_axi_arvalid.value == 0, "not idle at the end"
    for p in range(NR):                                  # no burst more than the page boundaries require
        need = sum((a + n - 1) // 64 - a // 64 + 1 for a, n in reqs[p] if n)
        assert bts[p] == need, f"port {p}: {bts[p]} bursts, {need} needed"
    await RisingEdge(dut.clk)
    return cyc


def rand_reqs(rng, n, longest):
    rs = []
    for k in range(n):
        a = rng.randrange(1 << WAW) if k % 4 == 0 else rng.randrange(1 << 20)
        if k % 5 == 1:
            a = a // 64 * 64 + rng.choice([0, 1, 62, 63])
        n = rng.choice([0, 1, 2, 63, 64, 65, 128, rng.randint(1, longest)])
        rs.append((min(a, (1 << WAW) - 1 - n), n))
    return rs


@cocotb.test(timeout_time=20, timeout_unit="ms")
async def reads(dut):
    """Random requests on every port, five stall patterns."""
    await reset(dut)
    rng = random.Random(1)
    for k, (p_ar, p_r, p_rd) in enumerate(((1, 1, 1), (0.3, 0.9, 0.9), (0.9, 0.4, 1), (1, 1, 0.3), (0.5, 0.6, 0.6))):
        await run_reads(dut, [rand_reqs(rng, 24, 400) for _ in range(NR)], p_ar, p_r, p_rd, k)


@cocotb.test(timeout_time=5, timeout_unit="ms")
async def read_rate(dut):
    """Long streams on every port without stalls: the shared R channel stays at least 97% busy."""
    await reset(dut)
    n = 3000
    cyc = await run_reads(dut, [[(p * 5000 + 7, n)] for p in range(NR)], 1, 1, 1, 5)
    dut._log.info(f"NR = {NR}: {NR * n} words in {cyc} cycles")
    assert NR * n / cyc > 0.97, f"{NR * n} words took {cyc} cycles"


@cocotb.test(timeout_time=5, timeout_unit="ms")
async def writes(dut):
    """Strobed single-beat writes, AW and W accepted in any order, late B responses; wr_quiet only when all are done."""
    await reset(dut)
    rng = random.Random(3)
    ws = [(rng.randrange(1 << WAW), rng.getrandbits(512), rng.getrandbits(64)) for _ in range(300)]
    i, aw, w, b_sent = 0, [], [], 0
    for _ in range(20000):
        v = i < len(ws) and rng.random() < 0.8 or (i < len(ws) and dut.wr_valid.value == 1 and hold)
        dut.wr_valid.value = int(v)
        if v:
            dut.wr_addr.value, dut.wr_data.value, dut.wr_strb.value = ws[i]
        awr, wr, b = rng.random() < 0.6, rng.random() < 0.6, b_sent < min(len(aw), len(w)) and rng.random() < 0.3
        dut.m_axi_awready.value, dut.m_axi_wready.value, dut.m_axi_bvalid.value = int(awr), int(wr), int(b)
        await ReadOnly()
        if awr and dut.m_axi_awvalid.value == 1:
            aw.append(dut.m_axi_awaddr.value.integer // 64)
        if wr and dut.m_axi_wvalid.value == 1:
            assert dut.m_axi_wlast.value == 1
            w.append((dut.m_axi_wdata.value.integer, dut.m_axi_wstrb.value.integer))
        hold = v and dut.wr_ready.value == 0
        if v and not hold:
            i += 1
        assert max(len(aw), len(w)) - b_sent <= 17, "too many writes in flight"
        quiet = dut.wr_quiet.value == 1
        assert not (quiet and b_sent < i), "wr_quiet with a write in flight"
        await RisingEdge(dut.clk)
        b_sent += b
        if b_sent == len(ws):
            break
    assert list(zip(aw, *zip(*w))) == ws, "writes differ"
