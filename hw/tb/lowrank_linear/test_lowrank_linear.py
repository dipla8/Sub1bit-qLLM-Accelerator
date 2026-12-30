"""U4 lowrank_linear (stages a-e fused, one slice) vs lowrank_golden: bf16 out, bit for bit.
Env FMT (F16 | F8X) and SHAPE: K = Qwen3-1.7B k_proj at full rank 640, DOWN = down_proj slice 1 (376 ranks)."""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import DATA, collect, drive, first_mismatch, start  # noqa: E402
import lowrank_golden as G  # noqa: E402
import packer as P  # noqa: E402
import vectors as Vx  # noqa: E402

FMT = os.environ.get("FMT", "F16")
fmt = G.FORMATS[FMT]
SHAPE = os.environ.get("SHAPE", "K")
IN, OUT, RS = (6144, 2048, 376) if SHAPE == "DOWN" else (2048, 1024, 640)
PL = OL = 32
LOW = ("x_valid", "w_valid", "so_valid", "m_ready")
REAL = ("L3_down_proj.npz", "L27_down_proj.npz") if SHAPE == "DOWN" else ("L0_k_proj.npz",)


def slice_case(case, ranks):
    """Golden bf16 out when this slice holds only `ranks` (the full linear when ranks = all)."""
    y = G.gemv_signs(case["z"][:, ranks], case["U"][:, ranks])
    return G.stage_e(y, case["e_z"], case["so"])


def streams(case, ranks, toks):
    words = [P.word_to_int(w) for w in P.pack_linear(case["V"], case["U"], ranks)]
    out = slice_case(case, ranks)
    xb, wb, sob, exp = [], [], [], []
    for t in toks:
        xb += [dict(x_x=P.ulanes_to_int(case["x"][t, b * PL:(b + 1) * PL], 16),
                    x_sp=P.ulanes_to_int(case["sp"][b * PL:(b + 1) * PL], 16)) for b in range(IN // PL)]
        wb += [dict(w_data=w) for w in words]
        sob += [dict(so_data=P.ulanes_to_int(case["so"][b * OL:(b + 1) * OL], 16)) for b in range(OUT // OL)]
        exp += [P.ulanes_to_int(out[t, b * OL:(b + 1) * OL], 16) for b in range(OUT // OL)]
    return xb, wb, sob, exp, len(words)


async def run(dut, case, ranks, toks, p_valid, p_ready, seed):
    xb, wb, sob, exp, nwords = streams(case, ranks, toks)
    tx, tw, tout = [], [], []
    cocotb.start_soon(drive(dut, xb, p_valid, random.Random(seed), tx, valid="x_valid", ready="x_ready"))
    cocotb.start_soon(drive(dut, wb, p_valid, random.Random(seed + 2), tw, valid="w_valid", ready="w_ready"))
    cocotb.start_soon(drive(dut, sob, p_valid, random.Random(seed + 3), None, valid="so_valid", ready="so_ready"))
    got = await collect(dut, len(exp), lambda d: d.m_out.value.integer, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    assert err is None, err
    return tx, tw, tout, nwords


def full_ranks(case):
    R = case["V"].shape[0]
    return np.arange(R) if R == RS else P.slice_ranges(R)[1]


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def full_rate_stream(dut):
    """All streams valid, consumer always ready, 3 tokens back to back: bit-exact, and the weight stream (the DDR
    side) runs at 1 word per cycle: no idle cycle between linears, inside one only the wait for the last z values
    (z is readable 16 cycles after its V row, the first U step reads it after C = ceil(RS/32) words)."""
    await start(dut, LOW)
    case = Vx.random_case(IN, OUT, RS, fmt, T=3, seed=21)
    tx, tw, tout, nw = await run(dut, case, np.arange(RS), range(3), 1.0, 1.0, 0)
    inside = [tw[k * nw + nw - 1] - tw[k * nw] + 1 - nw for k in range(3)]
    gaps = [tw[(k + 1) * nw] - tw[k * nw + nw - 1] - 1 for k in range(2)]
    first = tw[0] - tx[IN // PL - 1]
    tail = tout[OUT // OL - 1] - tw[nw - 1]
    wait = max(0, (16 if fmt.dz == 0 else 17) - -(-RS // 32))
    assert inside == [wait] * 3, f"weight stream stalled inside a linear: {inside} cycles, expected {wait}"
    assert gaps == [0, 0], f"weight stream idle between linears: {gaps} cycles (ping-pong x buffer should hide stage a)"
    dut._log.info(f"{FMT} {SHAPE}: {nw} weight words per linear at 1 word/cycle; gap between linears {gaps} cycles; "
                  f"last x beat -> first weight word {first}; last weight word -> last output beat {tail}")


@cocotb.test(timeout_time=8, timeout_unit="ms")
async def random_backpressure(dut):
    """Random gaps on all three inputs and a slow consumer, 2 tokens."""
    await start(dut, LOW)
    case = Vx.random_case(IN, OUT, RS, fmt, T=2, seed=22)
    await run(dut, case, np.arange(RS), range(2), 0.7, 0.3, 4)


@cocotb.test(timeout_time=10, timeout_unit="ms")
async def real_vectors(dut):
    """Real Qwen3-1.7B layers: sink token, worst token for the format, a random token (full rank for k_proj,
    slice 1's ranks for down_proj)."""
    await start(dut, LOW)
    for layer in REAL:
        toks = Vx.pick_tokens(str(DATA), layer, fmt, n=3)
        case = Vx.real_case(str(DATA), layer, fmt, toks)
        ranks = full_ranks(case)
        assert len(ranks) == RS
        await run(dut, case, ranks, range(len(toks)), 0.95, 0.9, 9)
        dut._log.info(f"{FMT} {layer}: tokens {toks}, ranks {ranks[0]}..{ranks[-1]}, {OUT} outputs each bit-exact")
