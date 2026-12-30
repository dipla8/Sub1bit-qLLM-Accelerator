"""The quantized checkpoint (.pt) -> what the accelerator has in DDR, plus the bit-exact software run (golden/).
The .pt is read without PyTorch: it is a zip file with a pickled index and one raw file per tensor."""
import os
import pickle
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "golden"))
import accel_golden as AG  # noqa: E402
import images  # noqa: E402
import layer_golden as LG  # noqa: E402
import lmhead_golden as LH  # noqa: E402
import lowrank_golden as G  # noqa: E402
import packer as P  # noqa: E402

# PARIS_NCH: memory channels = slices = lm_head units. 4: the DDR4 boards, every 7th weight word on chip; 8: HBM, all
# weights from memory.
NCH = int(os.environ.get("PARIS_NCH", "4"))
WPL, OCN = {4: (24224, 7), 8: (12176, 0)}[NCH]
H, PMAX, K = 2048, 2048, 64
FMT = G.FORMATS["F16"]
NAMES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
SHAPES = {"q": (2048, 2048, 992), "k": (2048, 1024, 640), "v": (2048, 1024, 640), "o": (2048, 2048, 992),
          "gate": (2048, 6144, 1504), "up": (2048, 6144, 1504), "down": (6144, 2048, 1504)}          # IN, OUT, rank
DTYPES = {"BFloat16Storage": "bf16", "FloatStorage": "<f4", "HalfStorage": "<f2", "IntStorage": "<i4",
          "LongStorage": "<i8", "CharStorage": "i1", "ByteStorage": "u1"}


class BadModel(Exception):
    pass


class Lazy:
    """A tensor of the .pt, read when asked for."""

    def __init__(self, st, offset, size, stride):
        self.st, self.offset, self.size, self.stride = st, offset, tuple(size), tuple(stride)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda st, offset, size, stride, *a: Lazy(st, offset, size, stride)
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
        raise BadModel(f"unexpected object in the checkpoint: {module}.{name}")

    def persistent_load(self, pid):
        return pid[1], pid[2]                              # dtype, file name


class Checkpoint:
    def __init__(self, path):
        try:
            self.z = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError) as e:
            raise BadModel(f"cannot open {path}: {e} (was the copy complete?)") from None
        idx = [n for n in self.z.namelist() if n.endswith("/data.pkl")]
        if len(idx) != 1:
            raise BadModel("this is not a PyTorch checkpoint")
        self.root = idx[0][:-len("data.pkl")]
        with self.z.open(idx[0]) as f:
            self.t = _Unpickler(f).load()
        self.nl = 1 + max((int(k.split(".")[2]) for k in self.t if k.startswith("model.layers.")), default=-1)
        self.nv = self.t["model.embed_tokens.weight"].size[0]

    def raw(self, name):
        """(numpy array, is_bf16); bf16 values as uint16 bit patterns."""
        if name not in self.t:
            raise BadModel(f"the checkpoint has no {name}")
        t = self.t[name]
        dt, key = t.st
        a = np.frombuffer(self.z.read(f"{self.root}data/{key}"), "<u2" if dt == "bf16" else dt)[t.offset:]
        want = tuple(int(np.prod(t.size[i + 1:])) for i in range(len(t.size)))
        if any(s != w and n > 1 for s, w, n in zip(t.stride, want, t.size)):
            raise BadModel(f"{name} is not stored contiguously")
        return a[:int(np.prod(t.size))].reshape(t.size), dt == "bf16"

    def bf16(self, name):
        a, isb = self.raw(name)
        return a.astype(np.uint16) if isb else LG.f32_to_bf16(a.astype(np.float32))

    def layer(self, i):
        """Layer i in the form of layer_golden.unpack_layer; signs stay packed until `signs`."""
        p, W = f"model.layers.{i}.", {}
        for n, path in NAMES.items():
            q = p + path + "."
            if q + "scale_mid" in self.t:
                raise BadModel(q + "scale_mid: the hardware has no stage for it (wrong --admm_type)")
            IN, OUT, R = SHAPES[n]
            vs, us = (tuple(int(x) for x in self.raw(q + s)[0]) for s in ("V_shape", "U_shape"))
            if vs != (R, IN) or us != (OUT, R):
                raise BadModel(f"{q} has V {vs} and U {us}; the hardware needs {(R, IN)} and {(OUT, R)}")
            V, U = (1 - 2 * np.unpackbits(self.raw(q + s)[0].view(np.uint8), axis=1, bitorder="little").astype(np.int8)
                    for s in ("V_packed", "U_packed"))    # bit 1 = -1, lowest bit first (nanoquant binary_packer)
            W[n] = {"V": V, "U": U, "sp": self.bf16(q + "scale_pre").reshape(-1),
                    "so": self.bf16(q + "scale_post").reshape(-1), "IN": IN, "OUT": OUT, "R": R}
        W["w_in"], W["w_post"] = self.bf16(p + "input_layernorm.weight"), self.bf16(p + "post_attention_layernorm.weight")
        W["q_norm"], W["k_norm"] = self.bf16(p + "self_attn.q_norm.weight"), self.bf16(p + "self_attn.k_norm.weight")
        return W


def inv_freq(theta=1e6):
    return (1.0 / theta ** (np.arange(0, 128, 2) / 128)).astype(np.float32)


def write_model(ck, out, progress):
    """All DDR and parameter images of the checkpoint into the directory `out`."""
    out = Path(out)
    emb = ck.bf16("model.embed_tokens.weight")
    if emb.shape[1] != H:
        raise BadModel(f"hidden size {emb.shape[1]}, expected {H}")
    np.save(out / "lm_head_bf16bits.npy", emb)
    del emb
    for f in ("lm_head_v4b_w8.npy", "lm_head_v4b_small.npz"):
        (out / f).unlink(missing_ok=True)
    prep = LH.prepare(str(out))
    prep["w4"].tofile(out / "w4.bin")
    prep["a"].astype(np.uint8).tofile(out / "a.bin")
    prep["sbits"].astype("<u2").tofile(out / "sbits.bin")
    fin = ck.bf16("model.norm.weight")
    invf = inv_freq()
    np.concatenate([np.concatenate(LG.rope_row(invf, p)) for p in range(PMAX)]).astype("<u2").tofile(out / "rope.bin")

    maps = [np.memmap(out / f"weights{c}.bin", np.uint8, "w+", shape=(ck.nl * WPL, P.WORD_BYTES)) for c in range(NCH)]
    par = []
    at = np.arange(ck.nl * WPL)                            # stream position -> DDR word (images.split_blob)
    addr = at
    if OCN:
        onchip = at % OCN == OCN - 1
        addr = np.where(onchip, np.count_nonzero(~onchip) + at // OCN, at - at // OCN)

    def put(region, base, vec):
        vec = np.asarray(vec, "<u2").reshape(-1, 32)
        for i, w in enumerate(vec):
            par.append(np.uint32((region << 16) | (base + i)).tobytes() + w.tobytes())

    for i in range(ck.nl):
        W = ck.layer(i)
        for c in range(NCH):
            w = np.concatenate([P.pack_linear(W[n]["V"], W[n]["U"], P.slice_ranges(W[n]["R"], NCH)[c]) for n in LG.LINS])
            maps[c][addr[i * WPL:(i + 1) * WPL]] = w
        put(0, i * 576, np.concatenate([W[n]["sp"] for n in LG.LINS]))     # the regions of images.param_words
        put(1, i * 640, np.concatenate([W[n]["so"] for n in LG.LINS]))
        put(2, i * 128, np.concatenate([W["w_in"], W["w_post"]]))
        put(3, i * 8, np.concatenate([W["q_norm"], W["k_norm"]]))
        progress(i + 1, ck.nl)
    put(2, ck.nl * 128, fin)
    for m in maps:
        m.flush()
    (out / "params.bin").write_bytes(b"".join(par))


class SoftwareModel:
    """The bit-exact model of the hardware (golden/), one layer in memory at a time."""

    def __init__(self, ck, out):
        self.ck, self.emb = ck, np.load(Path(out) / "lm_head_bf16bits.npy", mmap_mode="r")
        self.prep, self.fin = LH.prepare(str(out)), ck.bf16("model.norm.weight")
        self.caches, self.pos, self.h = [LG.new_cache() for _ in range(ck.nl)], 0, []     # h[pos][layer]

    def step(self, ids, progress=lambda i, n: None):
        """Runs the tokens `ids`; returns the id the lm_head picks after the last one."""
        x = [np.asarray(self.emb[t]) for t in ids]
        hs = [[] for _ in ids]
        for i in range(self.ck.nl):
            W = self.ck.layer(i)
            for j in range(len(ids)):
                x[j], _ = LG.decoder_layer(x[j], W, self.caches[i], *LG.rope_row(inv_freq(), self.pos + j), FMT)
                hs[j].append(x[j])
            progress(i + 1, self.ck.nl)
        self.pos += len(ids)
        self.h += hs
        return LH.v4_token_nch(LH.quantize_h(LG.rmsnorm(x[-1][None], self.fin))[0], self.prep, K, NCH)["best"]

    def lens(self, pos, ids):
        """After each layer at position pos: the best id if the lm_head ran there, its logit, and the logits and
        ranks of `ids`; plus the full softmax probabilities of `ids` after the last layer."""
        h = G.bf16_to_f32(LG.rmsnorm(np.stack(self.h[pos]), self.fin))
        lg = np.concatenate([h @ G.bf16_to_f32(np.asarray(self.emb[r:r + 8192])).T
                             for r in range(0, self.emb.shape[0], 8192)], 1)
        top = lg.argmax(1)
        rank = np.stack([(lg > lg[:, [i]]).sum(1) + 1 for i in ids], 1)
        last = lg[-1].astype(np.float64)
        p = np.exp(last - last.max())
        return {"top": top.tolist(), "rank": rank.tolist(), "logit": last[list(ids)].tolist(), "p": (p[list(ids)] / p.sum()).tolist()}
