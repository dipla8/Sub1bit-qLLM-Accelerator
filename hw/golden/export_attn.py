"""G8 data: real attention inputs of Qwen3-1.7B-Base (FP, bf16) for the L4 attention unit.
For each chosen layer and the same 512 wikitext2 tokens as G1/G7:
  q (T, 16, 128) after q_norm + RoPE, k (T, 8, 128) after k_norm + RoPE, v (T, 8, 128), all raw bf16 bits;
  o (T, 16, 128): the model's own attention output (the o_proj input, bf16), the reference the unit is scored against.
Writes <big_dir>/attn_L<layer>.npz (outside OneDrive). Run on Windows in the NanoQuant venv (GPU):
  C:\\Users\\konst\\venvs\\nanoquant\\Scripts\\python.exe hw/golden/export_attn.py ^
      C:\\Users\\konst\\nq_runs\\models\\Qwen3-1.7B-Base-ctx2048 C:\\Users\\konst\\nq_runs\\hw_data 1,3,20
"""
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb  # noqa: E402
from nanoquant.utils.data_utils import get_test_loaders  # noqa: E402

T = 512


def bits(t):
    return t.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)


def main(model_dir, big_dir, layers):
    layers = [int(x) for x in layers.split(",")]
    os.makedirs(big_dir, exist_ok=True)
    _, wt = get_test_loaders("wikitext2", seqlen=2048, model_name=model_dir)
    ids = wt.input_ids[:, :T].cuda()
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    cap, hooks = {}, []
    for L in layers:
        a = m.model.layers[L].self_attn
        hooks += [a.q_norm.register_forward_hook(lambda mod, i, o, L=L: cap.__setitem__((L, "q"), o[0].detach())),
                  a.k_norm.register_forward_hook(lambda mod, i, o, L=L: cap.__setitem__((L, "k"), o[0].detach())),
                  a.v_proj.register_forward_hook(lambda mod, i, o, L=L: cap.__setitem__((L, "v"), o[0].detach())),
                  a.o_proj.register_forward_pre_hook(lambda mod, i, L=L: cap.__setitem__((L, "o"), i[0][0].detach()))]
    with torch.no_grad():
        m(ids, use_cache=False)
        pos = torch.arange(T, device="cuda")[None]
        cos, sin = m.model.rotary_emb(cap[(layers[0], "q")][None], pos)
    for h in hooks:
        h.remove()
    hd = m.config.head_dim
    for L in layers:
        q = cap[(L, "q")]                                   # (T, nH, hd)
        k = cap[(L, "k")]                                   # (T, nKV, hd)
        v = cap[(L, "v")].view(T, -1, hd)
        o = cap[(L, "o")].view(T, -1, hd)
        qr, kr = apply_rotary_pos_emb(q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos, sin)
        qr, kr = qr[0].transpose(0, 1), kr[0].transpose(0, 1)
        assert qr.dtype == torch.bfloat16 and v.dtype == torch.bfloat16 and o.dtype == torch.bfloat16
        # check: our q/k/v reproduce the model's own attention output (fp32 softmax over bf16 inputs)
        rep = qr.shape[1] // kr.shape[1]
        s = torch.einsum("thd,shd->hts", qr.float(), kr.float().repeat_interleave(rep, 1)) / hd ** 0.5
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device="cuda"), 1), float("-inf"))
        ref = torch.einsum("hts,shd->thd", s.softmax(-1), v.float().repeat_interleave(rep, 1))
        err = ((ref - o.float()).norm() / o.float().norm()).item()
        np.savez_compressed(os.path.join(big_dir, f"attn_L{L}.npz"), q=bits(qr), k=bits(kr), v=bits(v), o=bits(o))
        print(f"layer {L}: q {tuple(qr.shape)} k {tuple(kr.shape)} v {tuple(v.shape)}; "
              f"fp32 recompute vs model o: rel err {err:.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
