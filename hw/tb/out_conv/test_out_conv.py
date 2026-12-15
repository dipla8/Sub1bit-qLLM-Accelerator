"""U3e out_conv vs lowrank_golden.stage_e: y words (512 lanes x 40 bits) + e_z, s_post beats -> bf16 beats."""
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

LANES, YW, OL = 512, 40, 32
NBW = LANES // OL
LAT = 6                      # word accepted -> its first output beat (out_conv.sv header)
YMASK = (1 << YW) - 1
LOW = ("s_valid", "so_valid", "m_ready")


def words_and_exp(ys, ezs, so):
    """ys: list of (LANES,) int arrays, ezs: e_z per word, so: (LANES,) s_post bits used for every word."""
    words, sob, exp = [], [], []
    for y, ez in zip(ys, ezs):
        words.append(dict(s_y=P.ulanes_to_int([int(v) & YMASK for v in y], YW), s_ez=int(ez) & 0xFFF))
        out = G.stage_e(np.asarray(y, np.int64), ez, so)
        for b in range(NBW):
            sob.append(dict(so_data=P.ulanes_to_int(so[b * OL:(b + 1) * OL], 16)))
            exp.append(P.ulanes_to_int(out[b * OL:(b + 1) * OL], 16))
    return words, sob, exp


async def run(dut, ys, ezs, so, p_valid, p_ready, seed):
    words, sob, exp = words_and_exp(ys, ezs, so)
    tin, tso, tout = [], [], []
    cocotb.start_soon(drive(dut, words, p_valid, random.Random(seed), tin))
    cocotb.start_soon(drive(dut, sob, p_valid, random.Random(seed + 2), tso, valid="so_valid", ready="so_ready"))
    got = await collect(dut, len(exp), lambda d: d.m_out.value.integer, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    if err is not None:
        i = next(k for k, (g, e) in enumerate(zip(got, exp)) if g != e)
        lanes = [(l, (got[i] >> 16 * l) & 0xFFFF, (exp[i] >> 16 * l) & 0xFFFF) for l in range(OL)
                 if ((got[i] ^ exp[i]) >> 16 * l) & 0xFFFF]
        err = f"beat {i}: (lane, got, expected) {[(l, hex(g), hex(e)) for l, g, e in lanes[:6]]}"
    assert err is None, err
    return tin, tout


def rand_y(rng, n=LANES, bits=YW):
    nb = rng.integers(0, bits, n)                                  # random magnitude scale per lane
    v = np.array([int(rng.integers(0, 1 << int(k))) if k else 0 for k in nb], dtype=object)
    v = v * rng.choice([-1, 1], n)
    v[rng.random(n) < 0.02] = 0
    return [int(t) for t in v]


def rand_so(rng):
    return Vx.f32_to_bf16_bits((np.exp(rng.normal(-6, 1, LANES)) * rng.choice([-1, 1], LANES)).astype(np.float32))


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def full_rate_latency(dut):
    """Continuous valid + ready: bit-exact; LANES/OL beats per word back to back; exact latency per word."""
    await start(dut, LOW)
    rng = np.random.default_rng(1)
    ys = [rand_y(rng) for _ in range(4)]
    tin, tout = await run(dut, ys, [-30, -5, 0, -60], rand_so(rng), 1.0, 1.0, 0)
    for w in range(4):
        o = tout[w * NBW:(w + 1) * NBW]
        assert all(b - a == 1 for a, b in zip(o, o[1:])), "beats of a word not back to back"
        assert o[0] - tin[w] == LAT, f"latency {o[0] - tin[w]} != {LAT}"
    per = {b - a for a, b in zip(tin, tin[1:])}
    assert per == {NBW + 1}, f"word period {per} != {NBW + 1}"
    dut._log.info(f"latency {LAT}, word period {NBW + 1} cycles ({NBW} beats + 1)")


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def random_backpressure(dut):
    """Random gaps on both inputs and a slow consumer."""
    await start(dut, LOW)
    rng = np.random.default_rng(2)
    await run(dut, [rand_y(rng) for _ in range(4)], [-20, -40, -1, -33], rand_so(rng), 0.6, 0.3, 3)


@cocotb.test(timeout_time=1, timeout_unit="ms")
async def rounding_corners(dut):
    """Ties to even (down and up), rounding carry into the exponent, extremes of the 40-bit range, |y| < 128
    (left shift), zero, negative and subnormal s_post."""
    await start(dut, LOW)
    so = np.full(LANES, 0x3F80, np.uint16)                         # 1.0: Ms = 128
    so[1::4] = 0xBF80                                               # -1.0
    so[2::4] = 0x0040                                               # subnormal: Ms = 64
    so[3::4] = 0x3FFF                                               # 1.9921875: Ms = 255
    base = [257, 259, 511, 1, 127, 255, 256, 0, -(1 << 39), (1 << 39) - 1, -((1 << 39) - 1), 3 << 30, 129, 385]
    y = [base[i % len(base)] * (1 if (i // len(base)) % 2 else -1) for i in range(LANES)]
    y = [v if v != 1 << 39 else -(1 << 39) for v in y]               # +2^39 does not exist in 40-bit signed
    await run(dut, [y], [10], so, 1.0, 1.0, 5)


@cocotb.test(timeout_time=3, timeout_unit="ms")
async def real_vectors(dut):
    """Golden y of real Qwen3-1.7B layers (full rank, sink and worst tokens) with their s_post."""
    await start(dut, LOW)
    for layer in ("L0_q_proj.npz", "L3_down_proj.npz"):
        for name in ("F16", "F8X"):
            fmt = G.FORMATS[name]
            toks = Vx.pick_tokens(str(DATA), layer, fmt, n=2)
            c = Vx.real_case(str(DATA), layer, fmt, toks)
            ys, ezs = [], []
            for t in range(len(toks)):
                ys += [c["y"][t, w * LANES:(w + 1) * LANES] for w in range(c["y"].shape[1] // LANES)]
                ezs += [int(c["e_z"][t, 0])] * (c["y"].shape[1] // LANES)
            so_words = c["so"]
            # each word w uses s_post[w*LANES ...]: run word by word with its own s_post slice
            for w, (y, ez) in enumerate(zip(ys, ezs)):
                k = w % (c["y"].shape[1] // LANES)
                await run(dut, [y], [ez], so_words[k * LANES:(k + 1) * LANES], 0.9, 0.8, 9 + w)
            dut._log.info(f"{name} {layer}: tokens {toks}, {len(ys)} y words bit-exact incl. stage-e rounding")
