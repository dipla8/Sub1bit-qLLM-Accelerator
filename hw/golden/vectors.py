"""G5: test vectors for the RTL units, generated on the fly from the golden model (no stale vector files).

  random_case(IN, OUT, R, fmt, T, seed)          random bf16 inputs with injected outliers, random ±1 signs
  real_case(data_dir, layer_file, fmt, tokens)   real NanoQuant weights + captured activations (G1 export)
  pick_tokens(data_dir, layer_file, fmt, n)      attention-sink token 0, the worst token for `fmt`, random ones

Each case is a dict with the inputs (bf16 bit patterns, ±1 matrices) and every golden intermediate from
lowrank_golden.linear(): q (lanes), sh (per-group alignment shift e_g - e_z, the U1 F8X input), qw, e_z, z, y, out.

CLI: python hw/golden/vectors.py hw/golden/data/qwen3-1.7b-nq-1.0   (prints a summary of every case kind)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowrank_golden as G  # noqa: E402


def f32_to_bf16_bits(f):
    """float32 -> bf16 bit patterns, round to nearest even."""
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def random_bf16(shape, rng, scale=1.0, outlier_frac=0.01, outlier_mag=300.0, zero_frac=0.01):
    v = rng.standard_normal(shape) * scale
    o = rng.random(shape) < outlier_frac
    v[o] *= outlier_mag
    v[rng.random(shape) < zero_frac] = 0.0
    return f32_to_bf16_bits(v.astype(np.float32))


def _finish(case, fmt):
    r = G.linear(case["x"], case["sp"], case["so"], case["V"], case["U"], fmt)
    g = case["x"].shape[-1] if fmt.group == 0 else fmt.group
    r["sh"] = (r["e_el"] - r["e_z"])[..., ::g]       # per-group alignment shift, 0..DZ
    case.update(r)
    case["fmt"] = fmt
    return case


def random_case(IN, OUT, R, fmt, T=4, seed=0):
    rng = np.random.default_rng(seed)
    case = {"x": random_bf16((T, IN), rng),
            "sp": f32_to_bf16_bits(np.exp(rng.normal(-1, 1, IN)).astype(np.float32)),
            "so": f32_to_bf16_bits((np.exp(rng.normal(-6, 1, OUT)) * rng.choice([-1, 1], OUT)).astype(np.float32)),
            "V": rng.choice(np.array([-1, 1], np.int8), (R, IN)),
            "U": rng.choice(np.array([-1, 1], np.int8), (OUT, R))}
    return _finish(case, fmt)


def real_case(data_dir, layer_file, fmt, tokens):
    d = np.load(os.path.join(data_dir, layer_file))
    case = {"x": d["x_bf16bits"][np.asarray(tokens)], "sp": d["s_pre_bf16bits"], "so": d["s_post_bf16bits"],
            "V": d["V"], "U": d["U"], "tokens": np.asarray(tokens)}
    return _finish(case, fmt)


def pick_tokens(data_dir, layer_file, fmt, n=4, seed=0):
    """Token 0 (attention sink), the token with the worst output error for `fmt`, then random distinct ones."""
    d = np.load(os.path.join(data_dir, layer_file))
    r = G.linear(d["x_bf16bits"], d["s_pre_bf16bits"], d["s_post_bf16bits"], d["V"], d["U"], fmt)
    out = G.bf16_to_f32(r["out"]).astype(np.float64)
    y32 = d["y_fp32"].astype(np.float64)
    err = np.linalg.norm(out - y32, axis=1) / np.linalg.norm(y32, axis=1)
    toks = [0, int(err.argmax())]
    rng = np.random.default_rng(seed)
    for t in rng.permutation(len(err)):
        if len(toks) >= n:
            break
        if int(t) not in toks:
            toks.append(int(t))
    return toks


if __name__ == "__main__":
    data_dir = sys.argv[1]
    for fmt in (G.FORMATS["F16"], G.FORMATS["F8X"]):
        c = random_case(2048, 1024, 64, fmt, T=2, seed=1)
        print(f"random {fmt.name}: q range [{c['q'].min()}, {c['q'].max()}], sh range [{c['sh'].min()}, {c['sh'].max()}], "
              f"z bits {G.signed_bits(np.abs(c['z']).max())}, y bits {G.signed_bits(np.abs(c['y']).max())}, e_z {c['e_z'].ravel()}")
        toks = pick_tokens(data_dir, "L3_down_proj.npz", fmt)
        c = real_case(data_dir, "L3_down_proj.npz", fmt, toks)
        print(f"real L3_down {fmt.name}: tokens {toks}, q range [{c['q'].min()}, {c['q'].max()}], "
              f"sh range [{c['sh'].min()}, {c['sh'].max()}], z bits {G.signed_bits(np.abs(c['z']).max())}")
