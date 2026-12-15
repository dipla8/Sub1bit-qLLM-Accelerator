"""U3a in_quant vs lowrank_golden.stage_a. Format from env FMT (F16 | F8X), vector length from env IN."""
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
IN = int(os.environ.get("IN", "2048"))
PL = 32
NB = IN // PL
LAT = 6                      # last input beat accepted -> first output beat (in_quant.sv header)
PERIOD = 2 * NB + 2          # cycles between the first beats of back-to-back vectors
bf = Vx.f32_to_bf16_bits


def vec_beats(x, sp):
    nb = len(x) // PL                                            # runtime length (s_nb), <= NB
    return [dict(s_x=P.ulanes_to_int(x[b * PL:(b + 1) * PL], 16), s_sp=P.ulanes_to_int(sp[b * PL:(b + 1) * PL], 16),
                 s_nb=nb) for b in range(nb)]


def expected(x, sp):
    nb = len(x) // PL
    q, e_el, _, e_z = G.stage_a(x[None], sp, fmt)
    if not np.any(((x & 0x7FFF) != 0) & ((sp & 0x7FFF) != 0)):      # all products zero: q = 0, sh and e_z unspecified
        return [(0, None, None, int(b == nb - 1)) for b in range(nb)]
    return [(P.lanes_to_int(q[0, b * PL:(b + 1) * PL], fmt.xw), int(e_el[0, b * PL] - e_z[0, 0]), int(e_z[0, 0]),
             int(b == nb - 1)) for b in range(nb)]


def read(dut):
    return (dut.m_q.value.integer, dut.m_sh.value.integer, dut.m_ez.value.signed_integer, int(dut.m_last.value))


async def run(dut, vecs, p_valid, p_ready, seed):
    beats, exp = [], []
    for x, sp in vecs:
        beats += vec_beats(x, sp)
        exp += expected(x, sp)
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), read, p_ready, random.Random(seed + 1), tout)
    got = [g if e[2] is not None else (g[0], None, None, g[3]) for g, e in zip(got, exp)]
    err = first_mismatch(got, exp)
    assert err is None, err
    return tin, tout


def rand_vec(rng, seed):
    r = np.random.default_rng(seed)
    return Vx.random_bf16(IN, r), bf(np.exp(r.normal(-1, 1, IN)).astype(np.float32))


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def full_rate_latency(dut):
    """Continuous valid + ready: bit-exact; inputs and outputs one beat per cycle within a vector; exact latency."""
    await start(dut)
    vecs = [rand_vec(None, s) for s in range(3)]
    tin, tout = await run(dut, vecs, 1.0, 1.0, 0)
    for v in range(3):
        i, o = tin[v * NB:(v + 1) * NB], tout[v * NB:(v + 1) * NB]
        assert all(b - a == 1 for a, b in zip(i, i[1:])), "input beats of a vector not back to back"
        assert all(b - a == 1 for a, b in zip(o, o[1:])), "output beats of a vector not back to back"
        assert o[0] - i[-1] == LAT, f"latency {o[0] - i[-1]} != {LAT}"
    per = {tin[(v + 1) * NB] - tin[v * NB] for v in range(2)}
    assert per == {PERIOD}, f"vector period {per} != {PERIOD}"
    dut._log.info(f"{FMT}: latency {LAT}, {NB} beats per pass, vector period {PERIOD} cycles")


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def random_backpressure(dut):
    """Random valid gaps and a slow consumer (the 4-deep output FIFO must fill and pause pass 2)."""
    await start(dut)
    await run(dut, [rand_vec(None, 10 + s) for s in range(4)], 0.7, 0.15, 3)


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def corners(dut):
    """All-zero vector, saturation (x significand 255, s_pre a power of two), subnormals, extreme exponents,
    a lone huge group among tiny ones (exercises the DZ floor), alternating signs."""
    await start(dut)
    rng = np.random.default_rng(7)
    one = np.full(IN, 0x3F80, np.uint16)
    vecs = [(np.zeros(IN, np.uint16), one)]
    x = np.full(IN, 0x3FFF, np.uint16)
    x[1::2] |= 0x8000
    vecs.append((x, one))                                                         # 1.9921875 * 1: rounds to 2^(XW-1)
    vecs.append((rng.integers(1, 0x80, IN).astype(np.uint16) | (rng.integers(0, 2, IN) << 15).astype(np.uint16),
                 bf(np.exp(rng.normal(0, 2, IN)).astype(np.float32))))           # subnormal x
    vecs.append((bf(np.where(rng.random(IN) < 0.5, 1e30, -3e29).astype(np.float32)),
                 bf(np.full(IN, 1e-30, np.float32))))                             # huge x, tiny s_pre
    vecs.append((bf(rng.normal(0, 1e-30, IN).astype(np.float32)), bf(np.full(IN, 1e-8, np.float32))))
    x = bf(rng.normal(0, 1e-3, IN).astype(np.float32))
    x[:32] = bf(rng.normal(0, 1e3, 32).astype(np.float32))
    x[64:96] = 0
    vecs.append((x, one))                                                         # one huge group, one zero group
    await run(dut, vecs, 1.0, 1.0, 5)


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def real_vectors(dut):
    """Real Qwen3-1.7B inputs with their s_pre: attention-sink token, worst token for the format, a random token."""
    await start(dut)
    layers = ("L0_q_proj.npz", "L0_gate_proj.npz") if IN == 2048 else ("L3_down_proj.npz", "L27_down_proj.npz")
    for layer in layers:
        toks = Vx.pick_tokens(str(DATA), layer, fmt, n=3)
        d = np.load(DATA / layer)
        await run(dut, [(d["x_bf16bits"][t], d["s_pre_bf16bits"]) for t in toks], 0.9, 0.8, 9)
        dut._log.info(f"{FMT} {layer}: tokens {toks} bit-exact")


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def runtime_lengths(dut):
    """Back-to-back vectors of different runtime lengths s_nb (the layer engine's 2048 / 6144 mix, scaled to IN)."""
    await start(dut)
    vecs = []
    for k, nb in enumerate([NB, max(1, NB // 3), 1, NB, max(1, NB // 2), 2]):
        x, sp = rand_vec(None, 40 + k)
        vecs.append((x[:nb * PL], sp[:nb * PL]))
    await run(dut, vecs, 0.8, 0.7, 5)
