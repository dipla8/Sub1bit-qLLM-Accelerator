"""E7: which first-pass format makes V4 (first pass -> top-K -> exact int8 rescore) work on the real lm_head?
recall@K = the fp32 argmax is among the first pass's K best rows (then the exact rescore can find it).
Formats (all with per-row or per-group scales computed from the bf16 weights, h in fp32 to isolate the weights):
  sign/row    1 bit + 8-bit row scale (the original V4 idea)       sign/g32  1 bit + one scale per 32 weights
  tern/row    {-1,0,+1} x row scale, threshold 0.7 mean|W| (TWN)   int2/row  4 uniform levels, step = row std
  int4/row    absmax per row                                        int4/g128 absmax per 128 weights
CLI: python hw/golden/v4_sweep.py hw/golden/data/qwen3-1.7b-nq-1.0 C:/Users/konst/nq_runs/hw_data -> v4_sweep.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowrank_golden as G  # noqa: E402

BITS = {"sign/row": 1.0, "sign/g32": 1.25, "tern/row": 1.58, "int2/row": 2.0, "int4/row": 4.0, "int4/g128": 4.125,
        "int8/row": 8.0}


def approx(Wf, name):
    if name == "sign/row":
        return np.sign(Wf) * np.abs(Wf).mean(1, keepdims=True)
    if name == "sign/g32":
        g = Wf.reshape(Wf.shape[0], -1, 32)
        return (np.sign(g) * np.abs(g).mean(2, keepdims=True)).reshape(Wf.shape)
    if name == "tern/row":
        th = 0.7 * np.abs(Wf).mean(1, keepdims=True)
        m = np.abs(Wf) > th
        alpha = (np.abs(Wf) * m).sum(1, keepdims=True) / np.maximum(m.sum(1, keepdims=True), 1)
        return np.sign(Wf) * m * alpha
    if name == "int2/row":
        d = Wf.std(1, keepdims=True)
        return (np.clip(np.floor(Wf / d), -2, 1) + 0.5) * d
    if name == "int4/row":
        d = np.abs(Wf).max(1, keepdims=True) / 7
        return np.clip(np.rint(Wf / d), -7, 7) * d
    if name == "int4/g128":
        g = Wf.reshape(Wf.shape[0], -1, 128)
        d = np.abs(g).max(2, keepdims=True) / 7
        return (np.clip(np.rint(g / d), -7, 7) * d).reshape(Wf.shape)
    if name == "int8/row":
        d = np.abs(Wf).max(1, keepdims=True) / 127
        return np.clip(np.rint(Wf / d), -127, 127) * d
    raise KeyError(name)


def main(data_dir, big_dir, Ks=(1, 4, 16, 64, 256)):
    d = np.load(os.path.join(data_dir, "lm_head_in.npz"))
    h = G.bf16_to_f32(d["h_bf16bits"]).astype(np.float32)
    ref = d["argmax_fp32"]
    Wb = np.load(os.path.join(big_dir, "lm_head_bf16bits.npy"), mmap_mode="r")
    V = Wb.shape[0]
    logits = {n: np.empty((h.shape[0], V), np.float32) for n in BITS}
    for r0 in range(0, V, 8192):
        Wf = G.bf16_to_f32(np.asarray(Wb[r0:r0 + 8192]))
        for n in BITS:
            logits[n][:, r0:r0 + 8192] = h @ approx(Wf, n).astype(np.float32).T
    res = {"tokens": int(h.shape[0]), "vocab": int(V), "MB_per_pass_1.7B": {}, "recall_at_K": {}, "median_rank": {}}
    for n, L in logits.items():
        lref = L[np.arange(len(ref)), ref]
        rank = (L > lref[:, None]).sum(1)
        res["recall_at_K"][n] = {int(K): float((rank < K).mean()) for K in Ks}
        res["median_rank"][n] = float(np.median(rank))
        res["MB_per_pass_1.7B"][n] = round(V * 2048 * BITS[n] / 8 / 2**20, 1)
        print(f"{n:10s} {BITS[n]:5.2f} bit  {res['MB_per_pass_1.7B'][n]:7.1f} MB  median rank {res['median_rank'][n]:7.1f}  "
              + "  ".join(f"R@{K} {res['recall_at_K'][n][int(K)]:.3f}" for K in Ks))
    json.dump(res, open(os.path.join(data_dir, "v4_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
