"""G3 preview: single-linear output error of candidate activation formats on real exported layers.

The input to GEMV#1 (x̃ = s_pre ⊙ x) is quantized per format; both sign-GEMVs are then exact
(integer adds, z kept wide unless noted), then ⊙ s_post. Error is measured against the fp32-math
reference y_fp32 and compared with PyTorch's own bf16 error (the GPU rounding floor).
float64 matmuls are exact here (all partial sums < 2^53).

Usage: python hw/golden/format_sweep.py hw/golden/data/qwen3-1.7b-nq-1.0
"""
import json
import os
import sys

import numpy as np


def bf(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def q_int(xt, bits, group=None, pow2=False):
    """Symmetric quantization per token (or per group of `group` inputs). Returns the represented values."""
    T, n = xt.shape
    g = n if group is None else group
    xg = xt.reshape(T, n // g, g)
    amax = np.abs(xg).max(-1, keepdims=True)
    amax[amax == 0] = 1
    qmax = 2 ** (bits - 1) - 1
    s = amax / qmax
    if pow2:  # shared power-of-two exponent (block floating point / MX-style)
        s = 2.0 ** np.ceil(np.log2(s))
    q = np.clip(np.rint(xg / s), -qmax - 1, qmax)
    return (q * s).reshape(T, n)


FORMATS = {
    "int8 per-token": lambda v: q_int(v, 8),
    "int8 + exp/group32 (MX)": lambda v: q_int(v, 8, 32, pow2=True),
    "int8 + exp/group128": lambda v: q_int(v, 8, 128, pow2=True),
    "int16 per-token": lambda v: q_int(v, 16),
    "bf16->fixed24 blockexp": lambda v: q_int(v, 24, pow2=True),
}


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def worst_tok(a, b):
    return (np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max()


def main(data_dir):
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    res = {}
    print(f"{'layer':16s} {'format':26s} {'rel err':>8s} {'worst tok':>9s}   (torch bf16 floor)")
    for n, L in meta["layers"].items():
        d = np.load(os.path.join(data_dir, L["file"]))
        x = bf(d["x_bf16bits"]).astype(np.float64)
        sp = bf(d["s_pre_bf16bits"]).astype(np.float64)
        so = bf(d["s_post_bf16bits"]).astype(np.float64)
        V, U = d["V"].astype(np.float64), d["U"].astype(np.float64)
        y32 = d["y_fp32"].astype(np.float64)
        yt = bf(d["y_torch_bf16bits"]).astype(np.float64)
        xt = x * sp
        name = L["file"][:-4]
        res[name] = {"torch_bf16_floor": rel(yt, y32)}
        for f, fn in FORMATS.items():
            z = fn(xt) @ V.T
            variants = [("", z)] + ([(" + z int8", q_int(z, 8))] if f == "int8 per-token" else [])
            for suffix, zz in variants:
                y = (zz @ U.T) * so
                res[name][f + suffix] = {"rel": rel(y, y32), "worst_token": worst_tok(y, y32)}
                print(f"{name:16s} {f + suffix:26s} {rel(y, y32):8.2e} {worst_tok(y, y32):9.2e}   ({rel(yt, y32):.2e})")
        print()
    json.dump(res, open(os.path.join(data_dir, "format_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
