"""O1 + O2 v4_lmhead vs lmhead_golden (G7): candidates (exact order) and the chosen token, bit-exact.
The testbench plays the row fetcher: it reads the K candidate indices from c_* and streams those int8 rows into r_*.
Vocab rows V0 .. V0+NV-1 from env (one slice's range, shortened for simulation time)."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import BIG, DATA, collect, drive, start  # noqa: E402
import lmhead_golden as LG  # noqa: E402
import packer as P  # noqa: E402
import vectors as Vx  # noqa: E402

NV = int(os.environ.get("NV", "1024"))
V0 = int(os.environ.get("V0", "0"))
K, H, PL = 64, 2048, 32
LOW = ("x_valid", "p_valid", "r_valid", "c_ready", "m_ready")


def x_beats(h):
    return [dict(x_h=P.ulanes_to_int(h[b * PL:(b + 1) * PL], 16)) for b in range(H // PL)]


def p_beats(prep):
    out = []
    for r in range(V0, V0 + NV):
        row = prep["w4"][r]
        out += [dict(p_data=P.word_to_int(row[j * 64:(j + 1) * 64]), p_a=int(prep["a"][r])) for j in range(H // 128)]
    return out


def r_beats(prep, cand):
    out = []
    for c in cand:
        row = np.asarray(prep["w8"][c]).view(np.uint8)
        out += [dict(r_data=P.word_to_int(row[j * 64:(j + 1) * 64]), r_scale=int(prep["sbits"][c]), r_idx=int(c))
                for j in range(H // 64)]
    return out


async def token(dut, prep, h, p_valid, p_ready, seed):
    """One token through the whole V4 flow; returns (cycles of the first pass, p word times)."""
    q = LG.quantize_h(h[None])[0]
    g = LG.v4_token(q, prep, K, rows=np.arange(V0, V0 + NV))
    rng = random.Random(seed)
    tp = []
    cocotb.start_soon(drive(dut, x_beats(h), p_valid, rng, None, valid="x_valid", ready="x_ready"))
    cocotb.start_soon(drive(dut, p_beats(prep), p_valid, random.Random(seed + 1), tp, valid="p_valid", ready="p_ready"))
    cand = await collect(dut, K, lambda d: d.c_idx.value.integer, p_ready, random.Random(seed + 2),
                         valid="c_valid", ready="c_ready")
    assert cand == [int(c) for c in g["cand"]], f"candidates differ at {next(i for i, (a, b) in enumerate(zip(cand, g['cand'])) if a != b)}"
    order = list(cand)
    random.Random(seed + 3).shuffle(order)                  # the fetcher may return rows in any order
    cocotb.start_soon(drive(dut, r_beats(prep, order), p_valid, random.Random(seed + 4), None,
                            valid="r_valid", ready="r_ready"))
    got = await collect(dut, 1, lambda d: d.m_idx.value.integer, p_ready, random.Random(seed + 5),
                        valid="m_valid", ready="m_ready")
    assert got[0] == g["best"], f"chose {got[0]}, golden {g['best']}"
    return tp, g


def synth_prep(seed):
    """Random lm_head slice with planted ties: duplicated int4 rows (equal first-pass scores) and duplicated int8
    rows + scales (equal rescore values), and row scales spread over 2^-60 .. 2^20 (exercises the aligned compare)."""
    rng = np.random.default_rng(seed)
    V = V0 + NV
    w4 = rng.integers(0, 256, (V, H // 2), dtype=np.uint8)
    a = rng.integers(1, 256, V).astype(np.uint8)
    w8 = rng.integers(-127, 128, (V, H), dtype=np.int64).astype(np.int8)
    sbits = Vx.f32_to_bf16_bits((2.0 ** rng.uniform(-60, 20, V)).astype(np.float32))
    for d, s in ((V0 + 5, V0 + 900), (V0 + 17, V0 + 18), (V0 + 300, V0 + 2)):
        w4[d], a[d], w8[d], sbits[d] = w4[s], a[s], w8[s], sbits[s]
    w4[V0 + 40:V0 + 60] = 0x77                                # 20 rows tied at the top score when h > 0 ...
    a[V0 + 40:V0 + 60] = 255
    w8[V0 + 40:V0 + 60] = 127                                 # ... and tied at the top exact value
    sbits[V0 + 40:V0 + 60] = Vx.f32_to_bf16_bits(np.float32(2.0 ** 30))
    return {"w4": w4, "a": a, "w8": w8, "sbits": sbits}


@cocotb.test(timeout_time=20, timeout_unit="ms")
async def random_with_ties(dut):
    """Synthetic slice with planted ties, two tokens; the first pass must stream at 1 word per cycle.
    Token 0 has h > 0, so the 20 tied rows fill the top of the list (tie order = index) and tie for the final pick
    (lowest index wins); token 1 has random signs."""
    await start(dut, LOW)
    prep = synth_prep(1)
    rng = np.random.default_rng(2)
    for t in range(2):
        h = Vx.random_bf16(H, rng)
        if t == 0:
            h = h & 0x7FFF
        tp, g = await token(dut, prep, h, 1.0, 1.0, 10 * t)
        if t == 0:
            assert list(g["cand"][:20]) == list(range(V0 + 40, V0 + 60)) and g["best"] == V0 + 40, "ties not exercised"
        stall = tp[-1] - tp[0] + 1 - len(tp)
        assert stall == 0, f"first pass stalled {stall} cycles"
        dut._log.info(f"token {t}: {len(tp)} first-pass words at 1 word/cycle, chose {g['best']}")


@cocotb.test(timeout_time=60, timeout_unit="ms")
async def real_lm_head(dut):
    """Real Qwen3-1.7B lm_head rows V0.. and real final hidden states (sink token, two others), random gaps."""
    await start(dut, LOW)
    prep = LG.prepare(str(BIG))
    d = np.load(DATA / "lm_head_in.npz")
    for n, t in enumerate((0, 100, 401)):
        _, g = await token(dut, prep, d["h_bf16bits"][t], 0.9, 0.8, 100 + 10 * n)
        dut._log.info(f"token {t}: {K} candidates in exact order, chose {g['best']} (bit-exact)")
