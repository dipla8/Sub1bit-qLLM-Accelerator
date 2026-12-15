"""U1 sign_addtree vs the golden model (lowrank_golden: z = V . qw). Format from env FMT (F16 | F8X)."""
import os
import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import DATA, collect, drive, first_mismatch, start  # noqa: E402
import lowrank_golden as G  # noqa: E402
import packer as P  # noqa: E402
import vectors as Vx  # noqa: E402

FMT = os.environ.get("FMT", "F16")
fmt = G.FORMATS[FMT]
LANES = 512
GROUP = LANES if fmt.group == 0 else fmt.group
GPW = LANES // GROUP              # groups per beat
SHW = 1 if fmt.dz == 0 else 4
QMAX = 2 ** (fmt.xw - 1) - 1
LAT = 3 + 9                       # 3 + log2(LANES), documented in sign_addtree.sv


def case_beats(case, toks, rows):
    """Beats + expected z for rows `rows` of V, for each token index in `toks` of a golden case."""
    beats, exp = [], []
    for t in toks:
        q, sh = case["q"][t], case["sh"][t]
        nw = q.size // LANES
        xw = [P.lanes_to_int(q[w * LANES:(w + 1) * LANES], fmt.xw) for w in range(nw)]
        sw = [0] * nw if fmt.dz == 0 else [P.ulanes_to_int(sh[w * GPW:(w + 1) * GPW], SHW) for w in range(nw)]
        for k in rows:
            vrow = case["V"][k]
            for w in range(nw):
                beats.append(dict(s_sign=P.signs_to_int(vrow[w * LANES:(w + 1) * LANES]),
                                  s_x=xw[w], s_sh=sw[w], s_last=int(w == nw - 1)))
            exp.append(int(case["z"][t, k]))
    return beats, exp


async def run(dut, beats, exp, p_valid, p_ready, seed):
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), lambda d: d.m_z.value.signed_integer, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    assert err is None, err
    return tin, tout


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def full_rate_latency(dut):
    """Continuous valid + ready: bit-exact, one beat per cycle, every z exactly LAT cycles after its last beat."""
    await start(dut)
    case = Vx.random_case(2048, 512, 40, fmt, T=1, seed=11)
    beats, exp = case_beats(case, [0], range(40))
    tin, tout = await run(dut, beats, exp, 1.0, 1.0, 0)
    assert all(b - a == 1 for a, b in zip(tin, tin[1:])), "input stalled: II != 1"
    last_in = [c for c, b in zip(tin, beats) if b["s_last"]]
    lat = {o - i for i, o in zip(last_in, tout)}
    assert lat == {LAT}, f"latency {lat} != {LAT}"
    dut._log.info(f"{FMT}: {len(beats)} beats, II 1, latency {LAT}")


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def random_backpressure(dut):
    """Random valid gaps and random ready on the output."""
    await start(dut)
    case = Vx.random_case(2048, 512, 48, fmt, T=2, seed=12)
    beats, exp = case_beats(case, [0, 1], range(48))
    await run(dut, beats, exp, 0.7, 0.3, 5)


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def fifo_full_throttle(dut):
    """Full-rate input, very slow consumer: the z FIFO must fill and s_ready must stall the input, losing nothing."""
    await start(dut)
    case = Vx.random_case(2048, 512, 80, fmt, T=1, seed=13)
    beats, exp = case_beats(case, [0], range(80))
    tin, _ = await run(dut, beats, exp, 1.0, 0.05, 6)
    stalls = sum(b - a - 1 for a, b in zip(tin, tin[1:]))
    assert stalls > 100, f"only {stalls} stall cycles: the FIFO never filled, the test proves nothing"
    dut._log.info(f"{FMT}: input stalled {stalls} cycles by a full z FIFO, all {len(exp)} z bit-exact")


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def corner_widths(dut):
    """Largest possible |z|: 19 beats (Qwen3-4B down_proj IN = 9728) of +-QMAX lanes at the largest shift."""
    await start(dut)
    rng = random.Random(3)
    nw, dz = 19, fmt.dz
    sh_all = 0 if dz == 0 else P.ulanes_to_int([dz] * GPW, SHW)
    beats, exp = [], []
    for kind in ("all +", "all -", "random"):
        z = 0
        for w in range(nw):
            if kind == "random":
                x = [rng.choice([-QMAX, QMAX, rng.randint(-QMAX, QMAX)]) for _ in range(LANES)]
                s = [rng.choice([-1, 1]) for _ in range(LANES)]
                sh = [rng.randint(0, dz) for _ in range(GPW)]
            else:
                x, s, sh = [QMAX] * LANES, [1 if kind == "all +" else -1] * LANES, [dz] * GPW
            z += sum(si * xi << sh[l // GROUP] for l, (si, xi) in enumerate(zip(s, x)))
            beats.append(dict(s_sign=P.signs_to_int(s), s_x=P.lanes_to_int(x, fmt.xw),
                              s_sh=sh_all if kind != "random" else (0 if dz == 0 else P.ulanes_to_int(sh, SHW)),
                              s_last=int(w == nw - 1)))
        exp.append(z)
    assert abs(exp[0]) < 2 ** 29, "test itself exceeds ZW"
    await run(dut, beats, exp, 1.0, 1.0, 7)
    dut._log.info(f"{FMT}: max |z| = {exp[0]} ({exp[0].bit_length() + 1} signed bits of 30)")


@cocotb.test(timeout_time=5, timeout_unit="ms")
async def real_vectors(dut):
    """Real Qwen3-1.7B NanoQuant rows: attention-sink token, worst outlier token, a random token."""
    await start(dut)
    for layer, n in (("L3_down_proj.npz", 48), ("L0_q_proj.npz", 32), ("L0_k_proj.npz", 16),
                     ("L0_gate_proj.npz", 16), ("L27_down_proj.npz", 32)):
        toks = Vx.pick_tokens(str(DATA), layer, fmt, n=3)
        case = Vx.real_case(str(DATA), layer, fmt, toks)
        R = case["V"].shape[0]
        rows = list(range(n // 2)) + list(range(R - n // 2, R))
        beats, exp = case_beats(case, range(len(toks)), rows)
        await run(dut, beats, exp, 0.9, 0.8, 9)
        dut._log.info(f"{FMT} {layer}: tokens {toks}, {len(exp)} z values bit-exact")
