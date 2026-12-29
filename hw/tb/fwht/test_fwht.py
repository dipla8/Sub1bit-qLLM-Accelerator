"""L3 fwht vs layer_golden.fwht_bf16 (q and o heads) and kv_quant (k and v heads into the int8 cache): random and
real heads, both modes interleaved, tags passed through, latency per mode."""
import random
import sys
from pathlib import Path

import cocotb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from tbutil import collect, drive, first_mismatch, start  # noqa: E402
from bf16tb import layer_npz, pack, rand_bf16  # noqa: E402
import layer_golden as LG  # noqa: E402

HD, PL = 128, 32
NBH, NKW = HD // PL, HD // 64
LAT_B, LAT_K = 29, 40          # final input beat -> first output word (fwht.sv header)
II_B, II_K = 15, 24            # cycles a head occupies the core (bf16 / KV mode)


def expected(x, kv, tag):
    """[(data, scale, kv, tag, last)] for one head."""
    x = np.asarray(x, np.uint16)
    if kv:
        k, ks = LG.kv_quant(x)
        return [(pack(k[w * 64:(w + 1) * 64], 8), int(ks), 1, tag, int(w == NKW - 1)) for w in range(NKW)]
    y = LG.fwht_bf16(x)
    return [(pack(y[b * PL:(b + 1) * PL]), 0, 0, tag, int(b == NBH - 1)) for b in range(NBH)]


def read(d):
    return (d.m_data.value.integer, d.m_scale.value.integer, d.m_kv.value.integer, d.m_tag.value.integer,
            d.m_last.value.integer)


async def run(dut, heads, kvs, p_valid, p_ready, seed):
    beats, exp, first = [], [], []
    for h, (x, kv) in enumerate(zip(heads, kvs)):
        tag = (h * 37 + 5) & 0xFF
        for b in range(NBH):
            beats.append(dict(s_x=pack(x[b * PL:(b + 1) * PL]), s_kv=int(kv), s_tag=tag))
        first.append(len(exp))
        exp += expected(x, kv, tag)
    tin, tout = [], []
    cocotb.start_soon(drive(dut, beats, p_valid, random.Random(seed), tin))
    got = await collect(dut, len(exp), read, p_ready, random.Random(seed + 1), tout)
    err = first_mismatch(got, exp)
    if err is not None:
        i = next(k for k, (g, e) in enumerate(zip(got, exp)) if g != e)
        g, e = got[i], exp[i]
        w = 8 if e[2] else 16
        bad = [(l, (g[0] >> w * l) & ((1 << w) - 1), (e[0] >> w * l) & ((1 << w) - 1)) for l in range(512 // w)
               if ((g[0] ^ e[0]) >> w * l) & ((1 << w) - 1)]
        err = (f"word {i}: scale/kv/tag/last got {g[1:]} expected {e[1:]}; (lane, got, expected) "
               f"{[(l, hex(a), hex(b)) for l, a, b in bad[:6]]}")
    assert err is None, err
    return tin, tout, first


def rand_heads(rng, n):
    hs = []
    for k in range(n):
        s = [1, 4, 12, 40, 100][k % 5]
        h = rand_bf16(rng, HD, -s, s, p_zero=0.05, p_sub=0.02)
        if k % 7 == 3:
            h[:] = 0                                             # all-zero head: +0 out, KV scale 0
        if k % 7 == 5:
            h[rng.integers(0, HD)] = 0x7F00 | rng.integers(0, 128)   # one huge lane (|y| near 2^22 after FWHT)
        hs.append(h)
    return hs


@cocotb.test()
async def latency(dut):
    """One head at a time, both modes: latency LAT_B / LAT_K."""
    await start(dut)
    rng = np.random.default_rng(4)
    for h, x in enumerate(rand_heads(rng, 6)):
        kv = h % 2 == 1
        tin, tout, _ = await run(dut, [x], [kv], 1.0, 1.0, 40 + h)
        assert tout[0] - tin[-1] == (LAT_K if kv else LAT_B), f"head {h} (kv={kv}): latency {tout[0] - tin[-1]}"


@cocotb.test()
async def full_rate_throughput(dut):
    """Back-to-back heads, both modes interleaved: bit-exact, each head starts as soon as the one before it leaves the core."""
    await start(dut)
    rng = np.random.default_rng(1)
    heads = rand_heads(rng, 14)
    kvs = [k % 3 != 0 for k in range(len(heads))]
    tin, tout, first = await run(dut, heads, kvs, 1.0, 1.0, 1)
    st = [tout[first[h]] - (LAT_K - LAT_B if kv else 0) for h, kv in enumerate(kvs)]   # the head's core start
    for h in range(3, len(heads)):
        want = II_K if kvs[h - 1] else II_B
        assert st[h] - st[h - 1] == want, f"head {h - 1} (kv={kvs[h - 1]}): period {st[h] - st[h - 1]} != {want}"


@cocotb.test()
async def stalls(dut):
    await start(dut)
    rng = np.random.default_rng(2)
    heads = rand_heads(rng, 20)
    await run(dut, heads, [bool(rng.integers(0, 2)) for _ in heads], 0.5, 0.4, 2)


@cocotb.test()
async def real_heads(dut):
    """Real head slices: hidden states (as k/v, KV mode) and attention outputs (as o, bf16 mode), layers 0, 1, 3."""
    await start(dut)
    rng = np.random.default_rng(3)
    heads, kvs = [], []
    for L in (0, 1, 3):
        d = layer_npz(L)
        for t in rng.choice(d["h_in"].shape[0], 3, replace=False):
            for h in rng.choice(16, 2, replace=False):
                heads += [d["h_in"][t][h * HD:(h + 1) * HD], d["o_in"][t][h * HD:(h + 1) * HD]]
                kvs += [True, False]
    await run(dut, heads, kvs, 0.9, 0.8, 3)
