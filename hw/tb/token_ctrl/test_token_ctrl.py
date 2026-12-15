"""O3 + O4 token_ctrl with mock engines: a DDR model (random latency and gaps, deterministic contents), a layer
engine that checks every embedding row it reads, and an lm_head whose 'model' is a fixed function of (input id, pos),
so the generated ids that the controller feeds back are checked end to end."""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, cycle, drive, start  # noqa: E402

NL = int(os.environ.get("NL", "4"))
NW, VOCAB, PMAX, BASE = 64, 151936, 32768, 0
LOW = ("start", "p_valid", "rd_valid", "x_ready", "l_done", "hr_valid", "o_ready", "rq_ready", "l_ready", "h_ready")


def word(addr):
    return random.Random(addr * 0x9E3779B97F4A7C15 % (1 << 64)).getrandbits(512)


def model(cur, pos):
    return (cur * 7919 + pos * 104729 + 17) % VOCAB


def expect(prompt, max_new, eos):
    """-> input id per position, generated ids, positions that run the lm_head."""
    ids_in, out, heads, pos, cur = [prompt[0]], [], [], 0, prompt[0]
    while True:
        if pos < len(prompt) - 1:
            nxt = prompt[pos + 1]
        else:
            heads.append(pos)
            nid = model(cur, pos)
            out.append(nid)
            if nid == eos or len(out) == max_new or pos + 1 == PMAX - 1:
                break
            nxt = nid
        pos, cur = pos + 1, nxt
        ids_in.append(cur)
    return ids_in, out, heads


class Mocks:
    """lat: DDR latency range; lbusy / hbusy: engine busy-cycle ranges; p: probability of a data beat / ready."""

    def __init__(self, dut, seed, lat=(10, 40), lbusy=(3, 20), hbusy=(5, 30), p=0.8):
        self.dut, self.rng = dut, random.Random(seed)
        self.lat, self.lbusy, self.hbusy, self.p = lat, lbusy, hbusy, p
        self.reqs, self.ids = [], []
        self.clear()
        for co in (self.ddr_req(), self.ddr_data(), self.layers(), self.head()):
            cocotb.start_soon(co)

    def clear(self):
        self.lg, self.hg, self.rq, self.busy, self.row_done, self.lstart = [], [], [], [], {}, {}
        self.hstall = 0

    def r(self, lo_hi):
        return self.rng.randint(*lo_hi)

    async def ddr_req(self):
        d = self.dut
        while True:
            d.rq_ready.value = int(self.rng.random() < self.p)
            await ReadOnly()
            if int(d.rq_valid.value) and int(d.rq_ready.value):
                self.reqs.append((int(d.rq_addr.value), int(d.rq_len.value)))
                self.rq.append(cycle())
            await RisingEdge(d.clk)

    async def ddr_data(self):
        d = self.dut
        while True:
            if not self.reqs:
                await RisingEdge(d.clk)
                continue
            addr, n = self.reqs.pop(0)
            for _ in range(self.r(self.lat)):
                await RisingEdge(d.clk)
            for i in range(n):
                while self.rng.random() >= self.p:
                    await RisingEdge(d.clk)
                d.rd_valid.value, d.rd_data.value = 1, word(addr + i)
                await RisingEdge(d.clk)
                d.rd_valid.value = 0

    async def layers(self):
        d = self.dut
        d.l_ready.value = 1
        while True:
            await ReadOnly()
            if not (int(d.l_valid.value) and int(d.l_ready.value)):
                await RisingEdge(d.clk)
                continue
            idx, pos, c0 = int(d.l_idx.value), int(d.l_pos.value), cycle()
            self.lg.append((idx, pos))
            self.lstart[(idx, pos)] = c0
            await RisingEdge(d.clk)
            d.l_ready.value = 0
            if idx == 0:                                   # read and check this token's embedding row
                tid, w = self.ids[pos], 0
                while w < NW:
                    d.x_ready.value = int(self.rng.random() < self.p)
                    await ReadOnly()
                    if int(d.x_valid.value) and int(d.x_ready.value):
                        assert int(d.x_data.value) == word(BASE + tid * NW + w), f"pos {pos}: row word {w} wrong"
                        assert int(d.x_last.value) == int(w == NW - 1), f"pos {pos}: x_last wrong at word {w}"
                        w += 1
                    await RisingEdge(d.clk)
                d.x_ready.value = 0
                self.row_done[pos] = cycle()
            for _ in range(self.r(self.lbusy)):
                await RisingEdge(d.clk)
            d.l_done.value = 1
            self.busy.append((c0, cycle()))
            await RisingEdge(d.clk)
            d.l_done.value = 0
            d.l_ready.value = 1

    async def head(self):
        d = self.dut
        d.h_ready.value = 1
        while True:
            await ReadOnly()
            if not (int(d.h_valid.value) and int(d.h_ready.value)):
                await RisingEdge(d.clk)
                continue
            pos, c0 = int(d.h_pos.value), cycle()
            self.hg.append(pos)
            await RisingEdge(d.clk)
            d.h_ready.value = 0
            for _ in range(self.r(self.hbusy)):
                await RisingEdge(d.clk)
            d.hr_valid.value, d.hr_id.value = 1, model(self.ids[pos], pos)
            while True:
                await ReadOnly()
                done = int(d.hr_ready.value)
                c1 = cycle()
                await RisingEdge(d.clk)
                if done:
                    break
                self.hstall += 1
            d.hr_valid.value = 0
            d.h_ready.value = 1
            self.busy.append((c0, c1))


async def run(dut, mk, prompt, max_new, eos, p_o=1.0, seed=0):
    ids_in, out, heads = expect(prompt, max_new, eos)
    mk.ids = ids_in
    mk.clear()
    dut.plen.value, dut.max_new.value, dut.eos.value = len(prompt), max_new, eos
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    cocotb.start_soon(drive(dut, [dict(p_id=i) for i in prompt], 0.7, random.Random(seed), None,
                            valid="p_valid", ready="p_ready"))
    tout = []
    got = await collect(dut, len(out), lambda d: (int(d.o_id.value), int(d.o_last.value)), p_o,
                        random.Random(seed + 1), tout, valid="o_valid", ready="o_ready")
    assert got == [(i, int(n == len(out) - 1)) for n, i in enumerate(out)], f"generated {got}, expected {out}"
    while int(dut.busy.value):
        await RisingEdge(dut.clk)
    assert mk.lg == [(l, p) for p in range(len(ids_in)) for l in range(NL)], "layer runs out of order"
    assert mk.hg == heads, f"lm_head ran at {mk.hg}, expected {heads}"
    return ids_in, out, tout


def gaps(busy):
    """Cycles from each engine's done (l_done / hr handshake) to the next engine's start handshake."""
    busy = sorted(busy)
    return [b[0] - a[1] for a, b in zip(busy, busy[1:])]


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def prompt_then_generate(dut):
    """5 prompt tokens then 6 generated, random engine / DDR timing; the prompt's rows are fetched ahead."""
    await start(dut, LOW)
    mk = Mocks(dut, 1)
    prompt = [11, 151935, 0, 4242, 777]
    ids_in, out, _ = await run(dut, mk, prompt, 6, VOCAB - 1, seed=2)
    late = [p for p in range(1, len(prompt)) if mk.rq[p] >= mk.lstart[(0, p)]]
    assert not late, f"prompt rows {late} were not requested ahead of their layer 0"
    dut._log.info(f"NL {NL}: {len(ids_in)} positions, generated {out}; prompt rows 1 .. {len(prompt) - 1} prefetched")


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def eos_and_max_new(dut):
    """Stop at EOS (with o_last on it), then a run that stops at max_new; one prompt token; a slow output reader."""
    await start(dut, LOW)
    mk = Mocks(dut, 3)
    _, out, _ = expect([5], 50, VOCAB - 1)
    eos = out[3]                                           # the model's 4th generated id becomes EOS
    assert eos not in out[:3]
    _, got, _ = await run(dut, mk, [5], 50, eos, p_o=0.3, seed=4)
    assert len(got) == 4 and got[-1] == eos
    _, got, _ = await run(dut, mk, [9, 8], 3, VOCAB - 1, p_o=0.5, seed=5)
    assert len(got) == 3
    _, got, _ = await run(dut, mk, [123], 1, VOCAB - 1, seed=6)
    assert len(got) == 1
    dut._log.info("EOS stop after 4 tokens, max_new = 3 and max_new = 1 stops, back to back")


@cocotb.test(timeout_time=4, timeout_unit="ms")
async def slow_output_reader(dut):
    """The host takes generated ids rarely: each lm_head result must wait (hr_ready low) until the previous id has
    been taken from o_*, so no id is lost or overwritten."""
    await start(dut, LOW)
    mk = Mocks(dut, 11)
    _, out, _ = await run(dut, mk, [3, 1, 4], 6, VOCAB - 1, p_o=0.002, seed=12)
    assert mk.hstall > 100, f"o_* never back-pressured the lm_head result ({mk.hstall} cycles)"
    dut._log.info(f"{len(out)} ids through a 0.2%-ready reader; lm_head result held {mk.hstall} cycles in total")


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def overhead(dut):
    """Fixed engine timing: every engine is started 1 cycle after the previous one finishes (the controller's whole
    overhead), and the row-fetch wait inside layer 0: hidden for prompt tokens, one DDR round trip per decode token."""
    await start(dut, LOW)
    mk = Mocks(dut, 7, lat=(20, 20), lbusy=(30, 30), hbusy=(50, 50), p=1.0)
    prompt, gen = [1, 2, 3, 4, 5, 6], 5
    ids_in, out, _ = await run(dut, mk, prompt, gen, VOCAB - 1, seed=8)
    g = gaps(mk.busy)
    assert len(g) == len(ids_in) * NL + gen - 1 and set(g) == {1}, f"hand-over gaps {sorted(set(g))}"
    wait = [mk.row_done[p] - mk.lstart[(0, p)] - NW for p in range(len(ids_in))]
    dut._log.info(f"NL {NL}: {len(ids_in)} positions ({len(prompt)} prompt, {gen} generated): {len(g)} hand-overs, "
                  f"1 cycle each; layer-0 wait for its row beyond the {NW} read cycles, per position: {wait}")
