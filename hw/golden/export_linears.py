"""G1: export real NanoQuant linears + captured activations for the HDL golden model.

For each selected NanoQuantLinear it saves, in one .npz:
  V        int8 ±1, (rank, in)     first sign matrix  (GEMV#1: z = V @ (s_pre*x))
  U        int8 ±1, (out, rank)    second sign matrix (GEMV#2: y = U @ (s_mid*z))
  s_pre    (in,), s_post (out,), s_mid (rank,) if present (NanoQuant default: absent = 1)
  x        (T, in)   real inputs of this linear (first T tokens of wikitext2 test)
  y_torch  (T, out)  the module's own output in the model dtype (PyTorch bf16 reference)
  y_fp32   (T, out)  same math in fp32 from the same x and scales (exact-math reference)
bf16 tensors are stored as their raw uint16 bit patterns (suffix "_bf16bits") so nothing is rounded;
fp32 tensors as float32. meta.json lists the shapes and dtypes.

Run on Windows in the NanoQuant venv (GPU):
  set TORCHDYNAMO_DISABLE=1
  C:\\Users\\konst\\venvs\\nanoquant\\Scripts\\python.exe hw/golden/export_linears.py ^
      C:\\Users\\konst\\nq_runs\\models\\Qwen3-1.7B-Base-ctx2048 C:\\Users\\konst\\nq_runs\\qwen3-1.7b-nq-1bit.pt ^
      hw/golden/data/qwen3-1.7b-nq-1.0
"""
import json
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from nanoquant.modules.linear import NanoQuantLinear  # noqa: E402
from nanoquant.utils.data_utils import get_test_loaders  # noqa: E402
from nanoquant.utils.load_utils import load_compressed_model  # noqa: E402

LAYERS = [
    "model.layers.0.self_attn.q_proj",   # attention, square
    "model.layers.0.self_attn.k_proj",   # attention, narrow output (KV)
    "model.layers.0.mlp.gate_proj",      # MLP, wide output
    "model.layers.3.mlp.down_proj",      # MLP, wide input; known massive-activation outlier case
    "model.layers.27.mlp.down_proj",     # last block
]
T = 512  # tokens captured per layer (position 0 = attention-sink token included)


def put(d, meta, name, t):
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:
        d[name + "_bf16bits"] = t.view(torch.int16).numpy().view(np.uint16)
        meta[name] = ["bf16", list(t.shape)]
    elif t.dtype == torch.int8:
        d[name] = t.numpy()
        meta[name] = ["int8", list(t.shape)]
    else:
        d[name] = t.float().numpy()
        meta[name] = [str(t.dtype).replace("torch.", ""), list(t.shape)]


def main(model_dir, ckpt, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    _, wt = get_test_loaders("wikitext2", seqlen=2048, model_name=model_dir)
    ids = wt.input_ids[:, :T].cuda()
    qm = load_compressed_model(model_dir, ckpt, 2048, "cuda").cuda().eval()
    mods = {n: m for n, m in qm.named_modules() if isinstance(m, NanoQuantLinear) and n in LAYERS}
    missing = set(LAYERS) - set(mods)
    assert not missing, f"layers not found: {missing}"

    cap = {}
    hooks = [m.register_forward_hook(
        lambda mod, inp, out, n=n: cap.__setitem__(n, (inp[0][0].detach(), out[0].detach())))
        for n, m in mods.items()]
    with torch.no_grad():
        qm(ids, use_cache=False)
    for h in hooks:
        h.remove()

    all_meta = {"model_dir": model_dir, "checkpoint": ckpt, "tokens": T, "dataset": "wikitext2 test, first tokens",
                "layers": {}}
    for n, m in mods.items():
        x, y = cap[n]
        V = m.V.detach()
        U = m.U.detach()
        assert torch.all((V == 1) | (V == -1)) and torch.all((U == 1) | (U == -1)), f"{n}: signs not ±1"
        s_pre = m.scale_pre.detach().reshape(-1)
        s_post = m.scale_post.detach().reshape(-1)
        s_mid = getattr(m, "scale_mid", None)
        with torch.no_grad():
            z = (x.float() * s_pre.float()) @ V.float().t()
            if s_mid is not None:
                z = z * s_mid.detach().reshape(-1).float()
            y32 = (z @ U.float().t()) * s_post.float()

        d, meta = {}, {}
        put(d, meta, "V", V.to(torch.int8))
        put(d, meta, "U", U.to(torch.int8))
        put(d, meta, "s_pre", s_pre)
        put(d, meta, "s_post", s_post)
        if s_mid is not None:
            put(d, meta, "s_mid", s_mid.detach().reshape(-1))
        put(d, meta, "x", x)
        put(d, meta, "y_torch", y)
        put(d, meta, "y_fp32", y32)
        fname = n.replace("model.layers.", "L").replace(".self_attn.", "_").replace(".mlp.", "_") + ".npz"
        np.savez_compressed(os.path.join(out_dir, fname), **d)
        rel = ((y.float() - y32).norm() / y32.norm()).item()
        all_meta["layers"][n] = {"file": fname, "in": int(V.shape[1]), "out": int(U.shape[0]), "rank": int(V.shape[0]),
                                 "has_s_mid": s_mid is not None, "tensors": meta,
                                 "rel_err_torch_vs_fp32": rel,
                                 "x_absmax": float(x.float().abs().max()), "x_rms": float(x.float().pow(2).mean().sqrt())}
        print(f"{n}: in {V.shape[1]} out {U.shape[0]} rank {V.shape[0]} s_mid {s_mid is not None} "
              f"x dtype {x.dtype} scale dtype {s_pre.dtype}  |torch-fp32|/|fp32| = {rel:.2e}  "
              f"x absmax {all_meta['layers'][n]['x_absmax']:.1f} rms {all_meta['layers'][n]['x_rms']:.3f}")
    json.dump(all_meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
