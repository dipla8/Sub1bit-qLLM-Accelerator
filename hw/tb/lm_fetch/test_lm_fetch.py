"""O5 the lm_head's DDR side on one channel (lm_pstream, lm_rfetch, rd_share as in accel_core): three tokens in a row,
each = a 64-word table row (the embedding port), the NVC int4 rows with their scales, 64 candidate int8 rows with their
scale and id. All data and the number of words read are checked; the first token also checks the speed: the int4 rows
must arrive at the DDR rate, scale words included."""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, cycle, drive, start  # noqa: E402
import images  # noqa: E402

NVC, PB, RB, TB, RATE, K, RW, C = int(os.environ.get("NVC", "288")), 100, 5000, 40000, 0.755, 64, 16, 1
NG = (NVC + 63) // 64


@cocotb.test(timeout_time=2, timeout_unit="ms")
async def three_tokens(dut):
    await start(dut, ("ld", "start", "p_ready", "c_valid", "r_ready", "t_rq_valid", "t_rd_ready"))
    rng = random.Random(1)
    w512 = lambda: rng.getrandbits(512)  # noqa: E731
    a = [rng.randrange(1, 256) for _ in range(NVC)]
    w4 = [[w512() for _ in range(RW)] for _ in range(NVC)]
    w8 = [[w512() for _ in range(32)] for _ in range(NVC)]
    sb = [rng.getrandbits(16) for _ in range(NVC)]
    img = {TB + i: w512() for i in range(256)}
    for r in range(NVC):
        g = PB + r // 64 * 1025
        img[g] = img.get(g, 0) | a[r] << (8 * (r % 64))
        img.update({g + 1 + RW * (r % 64) + j: w for j, w in enumerate(w4[r])})
        img.update({RB + 33 * r + 1 + j: w for j, w in enumerate(w8[r])})
        img[RB + 33 * r] = sb[r] | rng.getrandbits(400) << 16             # only bits 15:0 are the scale
    d = Path(os.environ["IMGDIR"])
    d.mkdir(parents=True, exist_ok=True)
    images.write_hex(d / "ddr0.hex", img)
    dut.ld.value = 1
    await RisingEdge(dut.clk)
    dut.ld.value = 0

    words = 0
    for tok, pr in enumerate((1.0, 0.6, 0.9)):
        t = 64 * tok
        cocotb.start_soon(drive(dut, [dict(t_rq_addr=TB + t, t_rq_len=64)], 1.0, None, None, "t_rq_valid", "t_rq_ready"))
        got = await collect(dut, 64, lambda d: d.t_rd_data.value.integer, 1.0, None, None, "t_rd_valid", "t_rd_ready")
        assert got == [img[TB + t + i] for i in range(64)], f"token {tok}: table row"

        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        tp = []
        got = await collect(dut, NVC * RW, lambda d: (d.p_data.value.integer, int(d.p_a.value)), pr,
                            random.Random(tok), tp, "p_valid", "p_ready")
        bad = [i for i, x in enumerate(got) if x != (w4[i // RW][i % RW], a[i // RW])]
        assert not bad, f"token {tok}: {len(bad)} int4 words or scales differ, first: row {bad[0] // RW} word {bad[0] % RW}"
        if tok == 0:
            rate = (len(tp) - 1 + NG - 1) / (tp[-1] - tp[0])
            assert abs(rate - RATE) < 0.006, f"int4 rows at {rate:.4f} words per cycle, DDR {RATE}"

        cand = rng.sample(range(NVC), K)                                   # the channel's rows; ids are 4 r + C
        cocotb.start_soon(drive(dut, [dict(c_idx=4 * r + C) for r in cand], pr, random.Random(tok + 5), None,
                                "c_valid", "c_ready"))
        got = await collect(dut, K * 32, lambda d: (d.r_data.value.integer, int(d.r_scale.value), int(d.r_idx.value)),
                            pr, random.Random(tok + 9), None, "r_valid", "r_ready")
        assert got == [(w8[r][j], sb[r], 4 * r + C) for r in cand for j in range(32)], f"token {tok}: int8 rows"
        words += 64 + NVC * RW + NG + K * 33
        for _ in range(100):
            await RisingEdge(dut.clk)
        await ReadOnly()
        assert not int(dut.busy.value) and int(dut.st_rd.value) == words, f"{int(dut.st_rd.value)} DDR words, not {words}"
        await RisingEdge(dut.clk)
    dut._log.info(f"3 tokens, {cycle()} cycles, {words} DDR words; int4 rows at {rate:.4f} words per cycle")
