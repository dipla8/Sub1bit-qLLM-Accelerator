"""O5 reduced model: the golden for tb/accel (rtl/accel_sim.sv). Real Qwen3-1.7B NanoQuant layers 0 and 1 (2 layers
deep), the model's final norm, and a reduced vocabulary S of NV tokens (the prompt's ids plus the lowest other ids,
ascending); ids inside the model are indices into S. The embedding is tied (the bf16 lm_head row of a token, checked
on all 128 exported layer-0 inputs); the lm_head is V4 (lmhead_golden: int4 first pass, K exact int8 rows) over the
rows of S. The same bit-exact units as the RTL, so the generated ids must match exactly.
aux_image(c, ...) builds the aux region of DDR channel c (rtl/accel_core.sv): 0 embedding rows, 1 RoPE table,
2 int4 lm_head groups, 3 int8 lm_head rows."""
import numpy as np

import images
import layer_golden as LG
import lmhead_golden as LH
import packer as P


def reduced_vocab(ids, nv):
    s = {int(i) for i in ids}
    out, i = sorted(s), 0
    while len(out) < nv:
        if i not in s:
            out.append(i)
        i += 1
    return np.array(sorted(out), np.int64)


def reduced_lmhead(big_dir, S):
    prep = LH.prepare(str(big_dir))
    emb = np.asarray(np.load(f"{big_dir}/lm_head_bf16bits.npy", mmap_mode="r")[S])
    sp = {"w4": prep["w4"][S], "a": prep["a"][S], "Ea": prep["Ea"], "sbits": prep["sbits"][S],
          "w8": np.asarray(prep["w8"][S])}
    return emb, sp


def generate(Ws, final_norm, inv_freq, emb, sp, prompt, max_new, eos, K, pmax, fmt, trace=None):
    """The token loop of rtl/token_loop.sv over the reduced model -> generated ids (reduced-vocabulary indices).
    trace (a list) collects the lm_head input of every generated token: rmsnorm(h, final_norm), bf16 bits."""
    caches = [LG.new_cache() for _ in Ws]
    out, pos, tok = [], 0, prompt[0]
    while True:
        cs, sn = LG.rope_row(inv_freq, pos)
        h = emb[tok]
        for slot, W in enumerate(Ws):
            h, _ = LG.decoder_layer(h, W, caches[slot], cs, sn, fmt)
        if pos < len(prompt) - 1:
            pos += 1
            tok = prompt[pos]
            continue
        hn = LG.rmsnorm(h[None], final_norm)
        if trace is not None:
            trace.append(hn[0])
        q = LH.quantize_h(hn)[0]
        nxt = LH.v4_token(q, sp, K)["best"]
        out.append(nxt)
        if nxt == eos or len(out) == max_new or pos == pmax - 1:
            return out
        pos += 1
        tok = nxt


def aux_image(c, base, emb, sp, inv_freq, pmax, img=None):
    img = {} if img is None else img
    if c == 0:                                           # embedding rows: 64 words per id
        for i, row in enumerate(emb):
            for j in range(64):
                img[base + 64 * i + j] = images.pack16(row[32 * j:32 * j + 32])
    elif c == 1:                                         # RoPE rows: [cos lo][cos hi][sin lo][sin hi]
        for p in range(pmax):
            cs, sn = LG.rope_row(inv_freq, p)
            for k, v in enumerate((cs[:32], cs[32:], sn[:32], sn[32:])):
                img[base + 4 * p + k] = images.pack16(v)
    elif c == 2:                                         # int4 groups: [scales][64 rows x 16 words]
        nv, gw = sp["w4"].shape[0], 1 + 64 * 16
        for g in range(nv // 64):
            a0 = base + g * gw
            img[a0] = int.from_bytes(np.asarray(sp["a"][64 * g:64 * g + 64], np.uint8).tobytes(), "little")
            for r in range(64):
                row = sp["w4"][64 * g + r]
                for j in range(16):
                    img[a0 + 1 + 16 * r + j] = P.word_to_int(row[j * 64:(j + 1) * 64])
    else:                                                # int8 rows: [bf16 scale][32 words]
        for i in range(sp["w8"].shape[0]):
            row = sp["w8"][i].view(np.uint8)
            img[base + 33 * i] = int(sp["sbits"][i])
            for j in range(32):
                img[base + 33 * i + 1 + j] = P.word_to_int(row[j * 64:(j + 1) * 64])
    return img
