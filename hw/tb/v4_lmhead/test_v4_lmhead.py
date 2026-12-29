"""O1 + O2 lm_head (NCH channels of v4_lmhead) vs lmhead_golden (G7): every channel's candidates (exact order) and the
chosen token, bit-exact. The testbench plays the channels' row streams and fetchers: it reads each channel's K
candidate ids from c_* and streams those int8 rows into its r_*. Vocabulary rows 0 .. NV-1 (NV, NCH from env)."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import BIG, DATA, collect, cycle, drive, start  # noqa: E402
import lmhead_golden as LG  # noqa: E402
import packer as P  # noqa: E402
import vectors as Vx  # noqa: E402

NV = int(os.environ.get("NV", "1150"))
NCH = int(os.environ.get("NCH", "4"))
K, H, PL, IW = 64, 2048, 32, 18
LOW = ("x_valid", "p_valid", "r_valid", "c_ready", "m_ready")


def x_beats(h):
    return [dict(x_h=P.ulanes_to_int(h[b * PL:(b + 1) * PL], 16)) for b in range(H // PL)]


def p_beats(prep, c):
    return [(P.word_to_int(prep["w4"][r][j * 64:(j + 1) * 64]), int(prep["a"][r]))
            for r in range(c, NV, NCH) for j in range(H // 128)]


def r_beats(prep, cand):
    out = []
    for i in cand:
        row = np.asarray(prep["w8"][i]).view(np.uint8)
        out += [(P.word_to_int(row[j * 64:(j + 1) * 64]), int(prep["sbits"][i]), int(i)) for j in range(H // 64)]
    return out


async def channels(dut, prep, p_valid, p_ready, seed, cands, tp):
    """All channels' p_* and r_* streams (independent random gaps; valid holds until taken) and c_* readers, until
    every channel has sent its candidate rows. cands[c]: the ids channel c put out; tp[c]: its p word times."""
    rng = random.Random(seed)
    ps, rs = [p_beats(prep, c) for c in range(NCH)], [None] * NCH
    pi, ri, pv, rv = [0] * NCH, [0] * NCH, [False] * NCH, [False] * NCH
    bits = lambda v: sum(int(b) << c for c, b in enumerate(v))  # noqa: E731
    while any(rs[c] is None or ri[c] < len(rs[c]) for c in range(NCH)):
        pd = pa = rd = rsc = rix = 0
        for c in range(NCH):
            pv[c] = pv[c] or (pi[c] < len(ps[c]) and rng.random() < p_valid)
            rv[c] = rv[c] or (rs[c] is not None and ri[c] < len(rs[c]) and rng.random() < p_valid)
            if pv[c]:
                pd |= ps[c][pi[c]][0] << (512 * c)
                pa |= ps[c][pi[c]][1] << (8 * c)
            if rv[c]:
                d, s, i = rs[c][ri[c]]
                rd, rsc, rix = rd | d << (512 * c), rsc | s << (16 * c), rix | i << (IW * c)
        cr = [rng.random() < p_ready for _ in range(NCH)]
        dut.p_valid.value, dut.p_data.value, dut.p_a.value = bits(pv), pd, pa
        dut.r_valid.value, dut.r_data.value, dut.r_scale.value, dut.r_idx.value = bits(rv), rd, rsc, rix
        dut.c_ready.value = bits(cr)
        await ReadOnly()
        prdy, rrdy, cval, cidx = (int(s.value) for s in (dut.p_ready, dut.r_ready, dut.c_valid, dut.c_idx))
        for c in range(NCH):
            if pv[c] and prdy >> c & 1:
                pv[c], pi[c] = False, pi[c] + 1
                tp[c].append(cycle())
            if rv[c] and rrdy >> c & 1:
                rv[c], ri[c] = False, ri[c] + 1
            if cr[c] and cval >> c & 1:
                cands[c].append(cidx >> (IW * c) & ((1 << IW) - 1))
                if len(cands[c]) == K:
                    order = list(cands[c])
                    rng.shuffle(order)                      # the fetcher may return rows in any order
                    rs[c] = r_beats(prep, order)
        await RisingEdge(dut.clk)
    dut.p_valid.value, dut.r_valid.value, dut.c_ready.value = 0, 0, 0


async def token(dut, prep, h, p_valid, p_ready, seed):
    """One token through the whole lm_head; returns (first-pass word times per channel, the golden result)."""
    g = LG.v4_token_nch(LG.quantize_h(h[None])[0], prep, K, NCH, rows=np.arange(NV))
    cands, tp = [[] for _ in range(NCH)], [[] for _ in range(NCH)]
    cocotb.start_soon(drive(dut, x_beats(h), p_valid, random.Random(seed), None, valid="x_valid", ready="x_ready"))
    cocotb.start_soon(channels(dut, prep, p_valid, p_ready, seed + 1, cands, tp))
    got = await collect(dut, 1, lambda d: d.m_idx.value.integer, p_ready, random.Random(seed + 5),
                        valid="m_valid", ready="m_ready")
    for c in range(NCH):
        assert cands[c] == [int(i) for i in g["ch"][c]["cand"]], f"channel {c}: candidates differ"
    assert got[0] == g["best"], f"chose {got[0]}, golden {g['best']}"
    return tp, g


def synth_prep(seed):
    """Random lm_head with planted ties: duplicated int4 rows (equal first-pass scores) and duplicated int8
    rows + scales (equal rescore values), and row scales spread over 2^-60 .. 2^20 (exercises the aligned compare)."""
    rng = np.random.default_rng(seed)
    w4 = rng.integers(0, 256, (NV, H // 2), dtype=np.uint8)
    a = rng.integers(1, 256, NV).astype(np.uint8)
    w8 = rng.integers(-127, 128, (NV, H), dtype=np.int64).astype(np.int8)
    sbits = Vx.f32_to_bf16_bits((2.0 ** rng.uniform(-60, 20, NV)).astype(np.float32))
    for d, s in ((5, 901), (17, 21), (302, 2)):               # pairs on the same channel
        w4[d], a[d], w8[d], sbits[d] = w4[s], a[s], w8[s], sbits[s]
    w4[41:60] = 0x77                                          # 19 rows tied at the top score when h > 0 ...
    a[41:60] = 255
    w8[41:60] = 127                                           # ... and tied at the top exact value. With 4 channels
    sbits[41:60] = Vx.f32_to_bf16_bits(np.float32(2.0 ** 30))  # the winners are 44, 41, 42, 43: 41 isn't the first
    return {"w4": w4, "a": a, "w8": w8, "sbits": sbits}


@cocotb.test(timeout_time=20, timeout_unit="ms")
async def random_with_ties(dut):
    """Synthetic rows with planted ties, four tokens; the first pass must stream at 1 word per cycle on every channel.
    Token 0 has h > 0, so the 19 tied rows top the lists (tie order = index) and tie for the final pick (lowest index
    wins); the other tokens have random signs."""
    await start(dut, LOW)
    prep = synth_prep(1)
    rng = np.random.default_rng(2)
    for t in range(4):
        h = Vx.random_bf16(H, rng)
        if t == 0:
            h = h & 0x7FFF
        tp, g = await token(dut, prep, h, 1.0, 1.0, 10 * t)
        if t == 0:
            tied = sorted(int(i) for r in g["ch"] for i in r["cand"] if 41 <= i < 60)
            assert tied == list(range(41, 60)) and g["best"] == 41, "ties not exercised"
        for c in range(NCH):
            stall = tp[c][-1] - tp[c][0] + 1 - len(tp[c])
            assert stall == 0, f"channel {c}: first pass stalled {stall} cycles"
        dut._log.info(f"token {t}: {[len(x) for x in tp]} first-pass words at 1 word/cycle, chose {g['best']} from "
                      f"channel winners {[r['best'] for r in g['ch']]}")


@cocotb.test(timeout_time=60, timeout_unit="ms")
async def real_lm_head(dut):
    """Real Qwen3-1.7B lm_head rows and real final hidden states (sink token, two others), random gaps."""
    await start(dut, LOW)
    prep = LG.prepare(str(BIG))
    d = np.load(DATA / "lm_head_in.npz")
    for n, t in enumerate((0, 100, 401)):
        _, g = await token(dut, prep, d["h_bf16bits"][t], 0.9, 0.8, 100 + 10 * n)
        dut._log.info(f"token {t}: {NCH} x {K} candidates in exact order, chose {g['best']} (bit-exact)")
