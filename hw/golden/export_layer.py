"""G6 data: one whole decoder layer of the NanoQuant Qwen3-1.7B checkpoint, plus the model's own inputs/outputs of it.

For each chosen layer L, <big_dir>/layer_L<L>.npz holds
  <lin>_V  packed sign bits of V (R, IN/8), bit 1 = -1, little-endian bit order    lin in q k v o gate up down
  <lin>_U  packed sign bits of U (OUT, R/8)
  <lin>_sp, <lin>_so   s_pre (IN,), s_post (OUT,) as raw bf16 bits
  w_in, w_post, q_norm, k_norm   the four RMSNorm weights (raw bf16 bits)
  h_in, h_out (T, H)   the decoder layer's input and output in the model (raw bf16 bits, PyTorch bf16 math)
  o_in (T, 2048), m_in (T, 6144)   the o_proj and down_proj inputs (attention output, SiLU(gate)*up), for diagnosis
and <big_dir>/model_global.npz holds final_norm, inv_freq (float32, the model's own), cos/sin (T, 128) raw bf16
bits as the model feeds them to apply_rotary_pos_emb, and ids (T + 1,). The embedding is tied to the lm_head
(config tie_word_embeddings), so lm_head_bf16bits.npy (export_lmhead.py) doubles as the embedding table.

Run on Windows in the NanoQuant venv (GPU):
  set TORCHDYNAMO_DISABLE=1
  C:\\Users\\konst\\venvs\\nanoquant\\Scripts\\python.exe hw/golden/export_layer.py ^
      C:\\Users\\konst\\nq_runs\\models\\Qwen3-1.7B-Base-ctx2048 C:\\Users\\konst\\nq_runs\\qwen3-1.7b-nq-1bit.pt ^
      C:\\Users\\konst\\nq_runs\\hw_data 0,1,3
"""
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from nanoquant.utils.data_utils import get_test_loaders  # noqa: E402
from nanoquant.utils.load_utils import load_compressed_model  # noqa: E402

T = 128
LINS = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def bits(t):
    return t.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)


def packsigns(s):
    s = s.detach().cpu()
    assert torch.all((s == 1) | (s == -1))
    return np.packbits((s == -1).numpy(), axis=1, bitorder="little")


def main(model_dir, ckpt, big_dir, layers):
    layers = [int(x) for x in layers.split(",")]
    os.makedirs(big_dir, exist_ok=True)
    _, wt = get_test_loaders("wikitext2", seqlen=2048, model_name=model_dir)
    ids = wt.input_ids[:, :T + 1]
    qm = load_compressed_model(model_dir, ckpt, 2048, "cuda").cuda().eval()
    cap, hooks = {}, []

    def first(x):
        return x[0] if isinstance(x, (tuple, list)) else x

    for L in layers:
        lay = qm.model.layers[L]
        hooks.append(lay.register_forward_pre_hook(
            lambda mod, a, kw, L=L: cap.__setitem__((L, "h_in"), (a[0] if a else kw["hidden_states"])[0].detach()),
            with_kwargs=True))
        hooks.append(lay.register_forward_hook(lambda mod, a, o, L=L: cap.__setitem__((L, "h_out"), first(o)[0].detach())))
        hooks.append(lay.self_attn.o_proj.register_forward_pre_hook(
            lambda mod, a, L=L: cap.__setitem__((L, "o_in"), a[0][0].detach())))
        hooks.append(lay.mlp.down_proj.register_forward_pre_hook(
            lambda mod, a, L=L: cap.__setitem__((L, "m_in"), a[0][0].detach())))
    with torch.no_grad():
        qm(ids[:, :T].cuda(), use_cache=False)
        pos = torch.arange(T, device="cuda")[None]
        dummy = torch.zeros(1, T, 128, dtype=torch.bfloat16, device="cuda")
        cos, sin = qm.model.rotary_emb(dummy, pos)
    for h in hooks:
        h.remove()

    for L in layers:
        lay = qm.model.layers[L]
        d = {}
        for name, path in LINS.items():
            m = lay.get_submodule(path)
            assert getattr(m, "scale_mid", None) is None, "s_mid present: the hardware has no stage c"
            d[name + "_V"] = packsigns(m.V)
            d[name + "_U"] = packsigns(m.U)
            d[name + "_sp"] = bits(m.scale_pre.reshape(-1))
            d[name + "_so"] = bits(m.scale_post.reshape(-1))
            d[name + "_shape"] = np.array([m.V.shape[1], m.U.shape[0], m.V.shape[0]])   # IN, OUT, R
        d["w_in"] = bits(lay.input_layernorm.weight)
        d["w_post"] = bits(lay.post_attention_layernorm.weight)
        d["q_norm"] = bits(lay.self_attn.q_norm.weight)
        d["k_norm"] = bits(lay.self_attn.k_norm.weight)
        for k in ("h_in", "h_out", "o_in", "m_in"):
            assert cap[(L, k)].dtype == torch.bfloat16, (k, cap[(L, k)].dtype)
            d[k] = bits(cap[(L, k)])
        np.savez_compressed(os.path.join(big_dir, f"layer_L{L}.npz"), **d)
        hin, hout = cap[(L, "h_in")].float(), cap[(L, "h_out")].float()
        print(f"layer {L}: shapes " + ", ".join(f"{n} {tuple(d[n + '_shape'])}" for n in LINS) +
              f"; |h_in| rms {hin.pow(2).mean().sqrt():.3f} max {hin.abs().max():.1f}; "
              f"|delta| rms {(hout - hin).pow(2).mean().sqrt():.3f}")
    np.savez_compressed(os.path.join(big_dir, "model_global.npz"), final_norm=bits(qm.model.norm.weight),
                        inv_freq=qm.model.rotary_emb.inv_freq.detach().float().cpu().numpy(),
                        cos=bits(cos[0]), sin=bits(sin[0]), ids=ids[0].numpy().astype(np.int64),
                        eps=np.float32(qm.config.rms_norm_eps), theta=np.float64(qm.config.rope_theta))
    print("cos/sin dtype", cos.dtype, tuple(cos.shape), "eps", qm.config.rms_norm_eps)


if __name__ == "__main__":
    main(*sys.argv[1:5])
