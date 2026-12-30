"""Memory images for the RTL layer engine (rtl/decoder_layer.sv) and the accelerator top, generated from the golden
layer data. They use the layout the RTL reads, so they are the reference for that layout:
  weight_blob  slice c's weight words: slot 0 .. n-1, linears q k v o gate up down, packer.pack_linear over the
               slice's rank range (packer.slice_ranges(R)[c]); rtl/weight_streamer.sv loops over it
  split_blob   the same words in the DDR order of a weight_streamer with on-chip weights (OCN > 0)
  kv_image     channel c's int8 KV cache (rtl/kv_cache.sv layout: per (slot, local head) region, blocks of 16 tokens
               = [scale word][K0 K1 V0 V1] x 16)
  param_words  decoder_layer's parameter memories (pw_* port): s_pre, s_post, norm weights, q/k norms, final norm
  write_hex    {address: word} -> $readmemh file (rtl/ddr_model.sv `ld`)"""
import numpy as np

import layer_golden as LG
import packer as P

NS, HPC = 4, 2


def pack16(vals):
    """bf16 bit patterns -> one int, lane i at bits [16i +: 16]."""
    return int.from_bytes(np.asarray(vals, "<u2").tobytes(), "little")


def pack8(vals):
    """int8 values -> one int, lane i at bits [8i +: 8]."""
    return int.from_bytes((np.asarray(vals, np.int64) & 0xFF).astype(np.uint8).tobytes(), "little")


def words_per_layer(W, c=0, ns=NS):
    return sum(P.n_words(W[n]["IN"], W[n]["OUT"], len(P.slice_ranges(W[n]["R"], ns)[c])) for n in LG.LINS)


def weight_blob(Ws, c, ns=NS):
    words = []
    for W in Ws:
        for n in LG.LINS:
            Wl = W[n]
            words += [P.word_to_int(w) for w in P.pack_linear(Wl["V"], Wl["U"], P.slice_ranges(Wl["R"], ns)[c])]
    return words


def split_blob(words, ocn):
    """Every ocn-th word (p % ocn == ocn - 1) goes on chip: [the streamed words in order] + [the on-chip words in
    order]. ocn = 0: unchanged."""
    if not ocn:
        return list(words)
    return [w for p, w in enumerate(words) if p % ocn != ocn - 1] + list(words[ocn - 1::ocn])


def kv_region(slot, j, pmax, base):
    return base + (slot * HPC + j) * (pmax // 16 * 65)


def kv_token_words(k, ks, v, vs):
    """One token of one KV head -> ([K0, K1, V0, V1] words, 32-bit scale-word field {vs, ks})."""
    k, v = np.asarray(k), np.asarray(v)
    return [pack8(k[:64]), pack8(k[64:]), pack8(v[:64]), pack8(v[64:])], int(ks) | (int(vs) << 16)


def kv_image(caches, c, upto, pmax, base, img=None):
    """Tokens 0 .. upto-1 of every slot's cache (layer_golden.new_cache dicts, slot = list index) for channel c."""
    img = {} if img is None else img
    for slot, cache in enumerate(caches):
        for j in range(HPC):
            h = HPC * c + j
            r0 = kv_region(slot, j, pmax, base)
            for t in range(upto):
                b, r = divmod(t, 16)
                blk = r0 + b * 65
                words, sc = kv_token_words(cache["k"][h][t], cache["ks"][h][t], cache["v"][h][t], cache["vs"][h][t])
                img[blk] = img.get(blk, 0) | (sc << (32 * r))
                for w, x in enumerate(words):
                    img[blk + 1 + 4 * r + w] = x
    return img


def param_words(Ws, final_norm, NL):
    """[(pw_addr, word)]: region 0 s_pre (576 words per slot), 1 s_post (640), 2 norms (128 per slot; final_norm at
    NL*128), 3 q/k norms (8 per slot)."""
    out = []

    def put(region, base, vec):
        vec = np.asarray(vec, np.uint16)
        out.extend(((region << 16) | (base + i), pack16(vec[32 * i:32 * i + 32])) for i in range(len(vec) // 32))

    for slot, W in enumerate(Ws):
        put(0, slot * 576, np.concatenate([W[n]["sp"] for n in LG.LINS]))
        put(1, slot * 640, np.concatenate([W[n]["so"] for n in LG.LINS]))
        put(2, slot * 128, np.concatenate([W["w_in"], W["w_post"]]))
        put(3, slot * 8, np.concatenate([W["q_norm"], W["k_norm"]]))
    put(2, NL * 128, final_norm)
    return out


def write_hex(path, img):
    """{address: 512-bit int} -> $readmemh text (@address lines where the addresses jump)."""
    lines, nxt = [], None
    for a in sorted(img):
        if a != nxt:
            lines.append(f"@{a:x}")
        lines.append(f"{img[a]:0128x}")
        nxt = a + 1
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
