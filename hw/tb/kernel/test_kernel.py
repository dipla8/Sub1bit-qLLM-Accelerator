"""B1 board layer end to end: the host's view. Buffers are written into 4 AXI memory banks (windows at byte address
(b + 1) << 32), the run is started through the AXI4-Lite ap_ctrl_hs registers, completion comes as the interrupt,
and the generated ids are read back from the io buffer. Golden: accel_golden.generate (reduced model, bit-exact).
  run 1: parameters loaded from the io buffer and the on-chip weights from the blobs (flags = 1), a 3-token prompt,
         max_new 2
  run 2: both kept (flags = 0; the on-chip part of the blobs in DDR is overwritten to prove it isn't read), a new 2-token prompt, eos = the third id the golden model generates (not
         among the first two), so the run must stop at it (count 3 of max_new 4); run 1's KV cache is overwritten"""
import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import ReadOnly, RisingEdge, with_timeout

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import BIG, cycle, start  # noqa: E402
import accel_golden as AG  # noqa: E402
import images  # noqa: E402
import layer_golden as LG  # noqa: E402

NL, NV, K, PMAX, KVBASE, AUXBASE, OCN = 2, 1152, 64, 64, 49152, 65536, 7
IOW = 196608                                         # io buffer: word offset inside bank 0's window
R = [NL * 576, NL * 640, NL * 128 + 64, NL * 8]
NPW = sum(R)
PO, OO = NPW, NPW + PMAX // 16
LOW = ("ld", "s_axi_awvalid", "s_axi_wvalid", "s_axi_bready", "s_axi_arvalid", "s_axi_rready")
WPL = 23936                                          # weight words per layer and bank
_M = {}


def model():
    if not _M:
        Ws = [LG.unpack_layer(BIG / f"layer_L{L}.npz") for L in (0, 1)]
        g = np.load(BIG / "model_global.npz")
        S = AG.reduced_vocab(g["ids"], NV)
        emb, sp = AG.reduced_lmhead(BIG, S)
        imgs = []
        for c in range(4):
            img = dict(enumerate(images.split_blob(images.weight_blob(Ws, c), OCN)))
            AG.aux_image(c, AUXBASE, emb, sp, g["inv_freq"], PMAX, img)
            imgs.append(img)
        off = [0, R[0], R[0] + R[1], R[0] + R[1] + R[2]]
        for a, w in images.param_words(Ws, g["final_norm"], NL):
            imgs[0][IOW + off[a >> 16] + (a & 0xFFFF)] = w
        _M.update(Ws=Ws, g=g, S=S, emb=emb, sp=sp, imgs=imgs)
    return _M


def golden(prompt, max_new, eos):
    m = model()
    return AG.generate(m["Ws"], m["g"]["final_norm"], m["g"]["inv_freq"], m["emb"], m["sp"], prompt, max_new, eos, K,
                       PMAX, LG.G.FORMATS["F16"])


async def load(dut, prompt, wipe_oc=False):
    imgs = [dict(i) for i in model()["imgs"]]
    if wipe_oc:
        for img in imgs:
            img.update((a, (1 << 512) - 1) for a in range(NL * WPL - NL * WPL // OCN, NL * WPL))
    for w in range((len(prompt) + 15) // 16):
        imgs[0][IOW + PO + w] = sum(int(t) << (32 * j) for j, t in enumerate(prompt[16 * w:16 * w + 16]))
    d = Path(os.environ["IMGDIR"])
    d.mkdir(parents=True, exist_ok=True)
    for c in range(4):
        images.write_hex(d / f"ddr{c}.hex", imgs[c])
    dut.ld.value = 1
    await RisingEdge(dut.clk)
    dut.ld.value = 0


async def wait_for(dut, sig):
    while True:
        await ReadOnly()
        if int(sig.value):
            return
        await RisingEdge(dut.clk)


async def lite_write(dut, addr, data):
    dut.s_axi_awaddr.value, dut.s_axi_wdata.value, dut.s_axi_wstrb.value = addr, data, 0xF
    dut.s_axi_awvalid.value, dut.s_axi_wvalid.value = 1, 1
    await wait_for(dut, dut.s_axi_awready)
    await RisingEdge(dut.clk)
    dut.s_axi_awvalid.value, dut.s_axi_wvalid.value, dut.s_axi_bready.value = 0, 0, 1
    await wait_for(dut, dut.s_axi_bvalid)
    await RisingEdge(dut.clk)
    dut.s_axi_bready.value = 0


async def lite_read(dut, addr):
    dut.s_axi_araddr.value, dut.s_axi_arvalid.value = addr, 1
    await wait_for(dut, dut.s_axi_arready)
    await RisingEdge(dut.clk)
    dut.s_axi_arvalid.value, dut.s_axi_rready.value = 0, 1
    await wait_for(dut, dut.s_axi_rvalid)
    v = int(dut.s_axi_rdata.value)
    await RisingEdge(dut.clk)
    dut.s_axi_rready.value = 0
    return v


async def peek(dut, w):
    dut.peek_addr.value = w
    await RisingEdge(dut.clk)
    await ReadOnly()
    v = int(dut.peek_data.value)
    await RisingEdge(dut.clk)
    return v


async def run(dut, prompt, max_new, eos, flags):
    for a, v in ((0x10, len(prompt)), (0x18, max_new), (0x20, eos), (0x28, flags)):
        await lite_write(dut, a, v)
    for b in range(4):
        await lite_write(dut, 0x30 + 12 * b, 0)
        await lite_write(dut, 0x34 + 12 * b, b + 1)
    await lite_write(dut, 0x60, (IOW * 64) & 0xFFFFFFFF)
    await lite_write(dut, 0x64, 1 + ((IOW * 64) >> 32))
    assert await lite_read(dut, 0x34 + 12 * 3) == 4 and await lite_read(dut, 0x28) == flags, "register read-back"
    assert (await lite_read(dut, 0x00)) & 0x4, "not idle before ap_start"
    t0 = cycle()
    await lite_write(dut, 0x00, 1)
    await with_timeout(RisingEdge(dut.interrupt), 20_000_000, "ns")
    cyc = cycle() - t0
    ctrl = await lite_read(dut, 0x00)
    assert ctrl & 0x2 and ctrl & 0x4 and not ctrl & 0x1, f"CTRL after done {ctrl:#x}"
    assert not (await lite_read(dut, 0x00)) & 0x2, "ap_done not cleared on read"
    assert await lite_read(dut, 0x0C) == 1, "ISR"
    await lite_write(dut, 0x0C, 1)
    assert not int(dut.interrupt.value), "interrupt still high after the ISR toggle"
    n = (await peek(dut, IOW + OO)) & 0xFFFFFFFF
    ids = []
    for i in range(n):
        if i % 16 == 0:
            w = await peek(dut, IOW + OO + 1 + i // 16)
        ids.append((w >> (32 * (i % 16))) & 0xFFFFFFFF)
    return ids, cyc


@cocotb.test()
async def two_runs(dut):
    await start(dut, LOW)
    await lite_write(dut, 0x04, 1)                    # GIE
    await lite_write(dut, 0x08, 1)                    # IER: done
    g = model()
    ids = np.searchsorted(g["S"], g["g"]["ids"])
    p1, p2 = [int(i) for i in ids[:3]], [int(i) for i in ids[5:7]]
    e1 = golden(p1, 2, (1 << 18) - 1)
    e2full = golden(p2, 4, (1 << 18) - 1)
    e2 = golden(p2, 4, e2full[2])
    assert e2 == e2full[:3] and e2full[2] not in e2full[:2], f"run 2 golden {e2full}"
    dut._log.info(f"run 1 prompt {p1} -> golden {e1}; run 2 prompt {p2} eos {e2full[2]} -> golden {e2}")
    await load(dut, p1)
    got, cyc = await run(dut, p1, 2, (1 << 18) - 1, 1)
    dut._log.info(f"run 1: {got} in {cyc} cycles")
    assert got == e1, f"run 1 generated {got}, golden {e1}"
    await load(dut, p2, wipe_oc=True)
    got, cyc = await run(dut, p2, 4, e2full[2], 0)
    dut._log.info(f"run 2: {got} in {cyc} cycles")
    assert got == e2, f"run 2 generated {got}, golden {e2}"
    st = [[(int(s.value) >> (32 * b)) & 0xFFFFFFFF for b in range(4)] for s in (dut.st_rbeats, dut.st_writes, dut.st_maxq)]
    dut._log.info(f"per bank: R beats {st[0]}, writes {st[1]}, deepest read queue {st[2]}")
