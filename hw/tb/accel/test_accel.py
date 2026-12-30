"""O5 end-to-end: prompt ids in, generated ids out, the whole accelerator (token loop, embedding fetch, RoPE fetch,
layer engine on NCH slices with the KV cache in DDR, final norm, V4 lm_head) against golden/accel_golden.generate on
the reduced model (real layers 0 and 1, NV-token vocabulary). Bit-exact: every generated id must match, and so must
the lm_head input of every generated token (the engine's f_* port, 2048 bf16 lanes, watched inside the core)."""
import json
import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import BIG, DATA, cycle, start  # noqa: E402
from bf16tb import unpack  # noqa: E402
import accel_golden as AG  # noqa: E402
import images  # noqa: E402
import layer_golden as LG  # noqa: E402

NL, NV, K, PMAX, KVBASE, AUXBASE = 2, 1152, 64, 64, 49152, 65536    # 288 rows per channel: 4 groups + a half
OCN = int(os.environ.get("OCN", "7"))
NCH = int(os.environ.get("NCH", "4"))                               # slices = lm_head units = memory channels
BW = int(os.environ.get("BW", "1000"))
LOW = ("ld", "ws_run", "ws_load", "start", "p_valid", "o_ready", "pw_valid")


async def setup(dut, Ws, g, emb, sp):
    await start(dut, LOW)
    d = Path(os.environ["IMGDIR"])
    d.mkdir(parents=True, exist_ok=True)
    for c in range(NCH):
        img = dict(enumerate(images.split_blob(images.weight_blob(Ws, c, NCH), OCN)))
        AG.aux_image(c, AUXBASE, emb, sp, g["inv_freq"], PMAX, img, NCH)
        images.write_hex(d / f"ddr{c}.hex", img)
    dut.ld.value = 1
    await RisingEdge(dut.clk)
    dut.ld.value = 0
    for a, w in images.param_words(Ws, g["final_norm"], NL):
        dut.pw_addr.value, dut.pw_data.value, dut.pw_valid.value = a, w, 1
        await RisingEdge(dut.clk)
    dut.pw_valid.value = 0
    dut.ws_load.value = 1
    await RisingEdge(dut.clk)
    dut.ws_run.value = 1
    await RisingEdge(dut.clk)


async def feed_prompt(dut, prompt):
    for t in prompt:
        dut.p_id.value, dut.p_valid.value = int(t), 1
        while True:
            await ReadOnly()
            ok = int(dut.p_ready.value)
            await RisingEdge(dut.clk)
            if ok:
                break
    dut.p_valid.value = 0


async def watch_f(dut, out):
    """Collect the decoder_layer's f_* beats (the final-norm output into the lm_head), 64 per token."""
    f = dut.u_core
    while True:
        await RisingEdge(dut.clk)
        await ReadOnly()
        if int(f.f_valid.value) and int(f.f_ready.value):
            out.append(f.f_data.value.integer)


@cocotb.test()
async def generate_tokens(dut):
    """A 3-token prompt, 3 generated tokens (no eos): ids, o_last, and the cycles per token."""
    Ws = [LG.unpack_layer(BIG / f"layer_L{L}.npz") for L in (0, 1)]
    g = np.load(BIG / "model_global.npz")
    S = AG.reduced_vocab(g["ids"], NV)
    emb, sp = AG.reduced_lmhead(BIG, S)
    prompt = [int(i) for i in np.searchsorted(S, g["ids"][:3])]
    max_new, eos = 3, (1 << 18) - 1
    hexp = []
    exp = AG.generate(Ws, g["final_norm"], g["inv_freq"], emb, sp, prompt, max_new, eos, K, PMAX, LG.G.FORMATS["F16"],
                      trace=hexp, nch=NCH)
    dut._log.info(f"prompt {prompt} (vocab ids {S[prompt].tolist()}), golden generates {exp} ({S[exp].tolist()})")
    await setup(dut, Ws, g, emb, sp)

    dut.plen.value, dut.max_new.value, dut.eos.value, dut.start.value = len(prompt), max_new, eos, 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    t0 = cycle()
    cocotb.start_soon(feed_prompt(dut, prompt))
    fbeats = []
    cocotb.start_soon(watch_f(dut, fbeats))
    got, times = [], []
    while True:
        dut.o_ready.value = 1
        await ReadOnly()
        if int(dut.o_valid.value):
            got.append((int(dut.o_id.value), int(dut.o_last.value)))
            times.append(cycle() - t0)
            if got[-1][1]:
                await RisingEdge(dut.clk)
                break
        await RisingEdge(dut.clk)
        assert cycle() - t0 < 2_000_000, f"timeout, got {got}"
    dut.o_ready.value = 0
    ids = [i for i, _ in got]
    assert len(fbeats) == 64 * len(exp), f"{len(fbeats)} f beats for {len(exp)} tokens"
    for t, he in enumerate(hexp):
        hg = np.concatenate([unpack(b, 32) for b in fbeats[64 * t:64 * t + 64]]).astype(np.uint16)
        bad = np.nonzero(hg != np.asarray(he, np.uint16))[0]
        assert not len(bad), f"token {t}: lm_head input differs in {len(bad)} lanes (first {bad[:5].tolist()})"
    assert ids == exp, f"generated {ids}, golden {exp}"
    assert [l for _, l in got] == [0] * (len(exp) - 1) + [1], "o_last"
    for _ in range(4):
        await RisingEdge(dut.clk)
    assert not int(dut.busy.value), "still busy after the last id"
    rd = int(dut.st_rd.value)
    words = [[(rd >> (32 * (3 * c + k))) & 0xFFFFFFFF for k in range(3)] for c in range(NCH)]
    res = {"bw_words_per_cycle": BW / 1000, "vocab": NV, "on_chip_every": OCN, "slices_and_lm_units": NCH, "prompt": prompt, "generated": ids, "cycles_at_output": times,
           "ddr_words_per_channel_weights_kv_aux": words}
    (DATA / f"o5_run_bw{BW}{'' if OCN == 7 else f'_ocn{OCN}'}{'' if NCH == 4 else f'_nch{NCH}'}.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    dut._log.info(f"ids {ids} at cycles {times}; DDR words (weights, kv, aux) {words}")
