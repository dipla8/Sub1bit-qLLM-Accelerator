"""L7 decoder_layer vs layer_golden.decoder_layer, bit-exact, on real Qwen3-1.7B NanoQuant layers 0 and 1 (slots 0, 1)
with the real weight records streamed from 4 simulated DDR channels (golden/images.py builds the images).
  layers_from_empty_cache  positions 0, 1, 2: the engine builds the KV cache itself; h after every layer (DUMP) and
                           rmsnorm(h, final_norm) after the last (FINAL)
  cache_block_boundary     the golden cache of positions 0..15 preloaded into DDR, then positions 16, 17 (the reads
                           cross the first 16-token block and its scale word)
  perf                     M3: cycles per layer and DDR use per channel at the bandwidth of the build (make BW=755 for
                           the U250's DDR4 channel); writes golden/data/qwen3-1.7b-nq-1.0/l7_perf_bw<BW>.json
                           (..._ocn<OCN>.json with on-chip weights: make BW=755 OCN=7)
  trace                    (manual: make BW=755 TESTCASE=trace) a 62-token cache preloaded, position 62 warms up,
                           position 63 is sampled every TW cycles (DDR words per port, idle cycles, weight-FIFO fill,
                           words taken by each slice); still bit-exact. Writes .../l7_trace_bw<BW>.json"""
import json
import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import BIG, DATA, cycle, start  # noqa: E402
from bf16tb import pack, unpack  # noqa: E402
import images  # noqa: E402
import layer_golden as LG  # noqa: E402

NS = int(os.environ.get("NS", "4"))              # slices = weight channels (the KV cache is always on channels 0..3)
NL, PMAX, KVBASE, WPL = 2, 64, 98304, {4: 24224, 8: 12176}[NS]
SLOTS = (0, 1)                       # real layer index in each slot
FMT = LG.G.FORMATS["F16"]
BW = int(os.environ.get("BW", "1000"))
OCN = int(os.environ.get("OCN", "0"))           # every OCN-th weight word on chip (0: all from DDR)
TAG = f"bw{BW}" + (f"_ocn{OCN}" if OCN else "") + (f"_ns{NS}" if NS != 4 else "")
LOW = ("ld", "ws_en", "c_valid", "x_valid", "f_ready", "pw_valid")
OP_LAYER, OP_FINAL, OP_DUMP = 0, 1, 2
_M = {}


def model():
    if not _M:
        _M["Ws"] = [LG.unpack_layer(BIG / f"layer_L{L}.npz") for L in SLOTS]
        _M["g"] = np.load(BIG / "model_global.npz")
        assert all(images.words_per_layer(W, c, NS) == WPL for W in _M["Ws"] for c in range(NS))
        _M["blobs"] = [dict(enumerate(images.split_blob(images.weight_blob(_M["Ws"], c, NS), OCN))) for c in range(NS)]
    return _M["Ws"], _M["g"]


async def setup(dut, kv_imgs=None):
    await start(dut, LOW)
    Ws, g = model()
    d = Path(os.environ["IMGDIR"])
    d.mkdir(parents=True, exist_ok=True)
    for c in range(NS):
        img = dict(_M["blobs"][c])
        if kv_imgs and c < 4:
            img.update(kv_imgs[c])
        images.write_hex(d / f"ddr{c}.hex", img)
    dut.ld.value = 1
    await RisingEdge(dut.clk)
    dut.ld.value = 0
    for a, w in images.param_words(Ws, g["final_norm"], NL):
        dut.pw_addr.value, dut.pw_data.value, dut.pw_valid.value = a, w, 1
        await RisingEdge(dut.clk)
    dut.pw_valid.value = 0
    dut.ws_en.value = 1
    await RisingEdge(dut.clk)


async def command(dut, op, slot=0, pos=0, x=None, n_out=0, limit=300000):
    """Issue one command (with the x load for c_load), collect n_out f beats, wait for done. -> (beats, cycles)."""
    cs, sn = LG.rope_row(model()[1]["inv_freq"], pos)
    dut.cs.value, dut.sn.value = pack(cs), pack(sn)
    dut.c_op.value, dut.c_layer.value, dut.c_pos.value, dut.c_load.value = op, slot, pos, int(x is not None)
    dut.c_valid.value = 1
    t0 = cycle()
    while True:
        await ReadOnly()
        ok = int(dut.c_ready.value)
        await RisingEdge(dut.clk)
        if ok:
            break
    dut.c_valid.value = 0
    if x is not None:
        for b in range(64):
            dut.x_data.value, dut.x_valid.value = pack(x[32 * b:32 * b + 32]), 1
            while True:
                await ReadOnly()
                ok = int(dut.x_ready.value)
                await RisingEdge(dut.clk)
                if ok:
                    break
        dut.x_valid.value = 0
    out = []
    dut.f_ready.value = int(n_out > 0)
    while True:
        await ReadOnly()
        if n_out and int(dut.f_valid.value):
            out.append(dut.f_data.value.integer)
        fin = int(dut.done.value)
        await RisingEdge(dut.clk)
        if fin:
            break
        assert cycle() - t0 < limit, f"op {op} slot {slot} pos {pos}: no done after {limit} cycles"
    dut.f_ready.value = 0
    assert len(out) == n_out, f"{len(out)} f beats, expected {n_out}"
    return out, cycle() - t0


def check(beats, exp, what):
    got = np.concatenate([unpack(b, 32) for b in beats]).astype(np.uint16)
    exp = np.asarray(exp, np.uint16)
    bad = np.nonzero(got != exp)[0]
    if len(bad):
        f = lambda b: LG.G.bf16_to_f32(b).astype(np.float64)  # noqa: E731
        rel = np.linalg.norm(f(got) - f(exp)) / max(np.linalg.norm(f(exp)), 1e-30)
        raise AssertionError(f"{what}: {len(bad)} of {len(exp)} lanes differ (first {bad[:5].tolist()}: got "
                             f"{[hex(v) for v in got[bad[:5]]]} expected {[hex(v) for v in exp[bad[:5]]]}); "
                             f"relative error {rel:.2e}")


def golden_token(caches, pos):
    Ws, g = model()
    cs, sn = LG.rope_row(g["inv_freq"], pos)
    h, hs = Ws[0]["h_in"][pos], []
    for slot, W in enumerate(Ws):
        h, _ = LG.decoder_layer(h, W, caches[slot], cs, sn, FMT)
        hs.append(h)
    return hs


async def run_token(dut, caches, pos, final=False, stats=None):
    Ws, g = model()
    hs = golden_token(caches, pos)
    for slot in range(NL):
        s0 = snapshot(dut)
        _, cyc = await command(dut, OP_LAYER, slot, pos, x=Ws[0]["h_in"][pos] if slot == 0 else None)
        if stats is not None:
            stats.append(dict(pos=pos, slot=slot, cycles=cyc, **delta(s0, snapshot(dut))))
        dut._log.info(f"pos {pos} slot {slot}: {cyc} cycles")
        h, _ = await command(dut, OP_DUMP, n_out=64)
        check(h, hs[slot], f"pos {pos} slot {slot} h")
    if final:
        y, _ = await command(dut, OP_FINAL, n_out=64)
        check(y, LG.rmsnorm(hs[-1][None], g["final_norm"])[0], f"pos {pos} final norm")


def snapshot(dut):
    v = lambda s, n: [(int(s.value) >> (32 * i)) & 0xFFFFFFFF for i in range(n)]  # noqa: E731
    rd = v(dut.st_rd, 2 * NS)
    return dict(w=rd[0::2], kv=rd[1::2], wr=v(dut.st_wr, NS), starved=v(dut.st_starved, NS), idle=v(dut.st_idle, NS),
                wstall=v(dut.wstall, NS))


def delta(a, b):
    return {k: [y - x for x, y in zip(a[k], b[k])] for k in a}


@cocotb.test()
async def layers_from_empty_cache(dut):
    await setup(dut)
    caches = [LG.new_cache() for _ in range(NL)]
    for pos in range(3):
        await run_token(dut, caches, pos, final=pos == 2)


@cocotb.test()
async def cache_block_boundary(dut):
    caches = [LG.new_cache() for _ in range(NL)]
    for pos in range(16):
        golden_token(caches, pos)
    kv = [images.kv_image(caches, c, 16, PMAX, KVBASE) for c in range(4)]
    await setup(dut, kv)
    for pos in (16, 17):
        await run_token(dut, caches, pos)


@cocotb.test()
async def perf(dut):
    """Layer time and DDR use (positions 0, 1; the second token's layers are measured in steady state)."""
    await setup(dut)
    caches = [LG.new_cache() for _ in range(NL)]
    stats = []
    for pos in range(2):
        await run_token(dut, caches, pos, stats=stats)
    rate = BW / 1000
    for s in stats:
        s["ddr_util"] = [round((w + k + wr) / (s["cycles"] * rate), 4) for w, k, wr in zip(s["w"], s["kv"], s["wr"])]
        s["weight_floor_cycles"] = round(WPL * (1 - 1 / OCN if OCN else 1) / rate)
    out = {"bw_words_per_cycle": rate, "on_chip_every": OCN, "words_per_layer_per_channel": WPL, "layers": stats}
    path = DATA / f"l7_perf_{TAG}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for s in stats:
        dut._log.info(f"pos {s['pos']} slot {s['slot']}: {s['cycles']} cycles (floor {s['weight_floor_cycles']}), "
                      f"DDR util {s['ddr_util']}, weight-starved slice cycles {s['wstall']}, idle {s['idle']}")
    last = stats[-1]
    assert BW == 1000 or min(last["ddr_util"]) > 0.80, f"DDR utilization {last['ddr_util']}"


@cocotb.test(skip=True)
async def trace(dut):
    """Where the cycles of one layer go: DDR use, FIFO fill and the slices' weight intake over time (position 63)."""
    TW, P0 = 64, 62
    caches = [LG.new_cache() for _ in range(NL)]
    for pos in range(P0):
        golden_token(caches, pos)
    kv = [images.kv_image(caches, c, P0, PMAX, KVBASE) for c in range(4)]
    await setup(dut, kv)
    await run_token(dut, caches, P0)
    v = lambda sig, n, w=32: [(int(sig.value) >> (w * i)) & ((1 << w) - 1) for i in range(n)]  # noqa: E731
    samples, marks, on = [], [], [True]
    t0 = cycle()

    async def sampler():
        while on[0]:
            await ReadOnly()
            rd = v(dut.st_rd, 2 * NS)
            samples.append(dict(t=cycle() - t0, w=rd[0::2], kv=rd[1::2], wr=v(dut.st_wr, NS), idle=v(dut.st_idle, NS),
                                starved=v(dut.st_starved, NS), wstall=v(dut.wstall, NS), take=v(dut.wtake, NS),
                                fill=v(dut.wfill, NS, 16), busy=int(dut.busy.value)))
            await ClockCycles(dut.clk, TW)

    cocotb.start_soon(sampler())
    Ws, _ = model()
    hs = golden_token(caches, P0 + 1)
    for slot in range(NL):
        ts = cycle() - t0
        _, cyc = await command(dut, OP_LAYER, slot, P0 + 1, x=Ws[0]["h_in"][P0 + 1] if slot == 0 else None)
        marks.append(dict(slot=slot, start=ts, end=ts + cyc))
        h, _ = await command(dut, OP_DUMP, n_out=64)
        check(h, hs[slot], f"pos {P0 + 1} slot {slot} h")
    on[0] = False
    await RisingEdge(dut.clk)
    lin_words = [{n: images.P.n_words(Ws[0][n]["IN"], Ws[0][n]["OUT"], len(images.P.slice_ranges(Ws[0][n]["R"], NS)[c]))
                  for n in LG.LINS} for c in range(NS)]
    out = {"bw_words_per_cycle": BW / 1000, "tw": TW, "pos": P0 + 1, "words_per_layer_per_channel": WPL,
           "linears": list(LG.LINS), "lin_words": lin_words, "layers": marks, "samples": samples}
    path = DATA / f"l7_trace_{TAG}.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8", newline="\n")
    dut._log.info(f"trace: {len(samples)} samples, layers {marks} -> {path}")
