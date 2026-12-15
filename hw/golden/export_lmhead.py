"""G7 data: the lm_head input (final-norm hidden state h) of the NanoQuant model for the same 512 wikitext2 tokens
as G1, plus the lm_head weight itself.
  <out_dir>/lm_head_in.npz : h_bf16bits (T, H) raw bf16 bits, labels (T,) next-token ids,
                             argmax_torch (T,) the model's own bf16 argmax, argmax_fp32 (T,) fp32 math on the same h, W
  <big_dir>/lm_head_bf16bits.npy : W (vocab, H) raw bf16 bits (622 MB for Qwen3-1.7B, so kept outside OneDrive)
Run on Windows in the NanoQuant venv (GPU):
  set TORCHDYNAMO_DISABLE=1
  C:\\Users\\konst\\venvs\\nanoquant\\Scripts\\python.exe hw/golden/export_lmhead.py ^
      C:\\Users\\konst\\nq_runs\\models\\Qwen3-1.7B-Base-ctx2048 C:\\Users\\konst\\nq_runs\\qwen3-1.7b-nq-1bit.pt ^
      hw/golden/data/qwen3-1.7b-nq-1.0 C:\\Users\\konst\\nq_runs\\hw_data
"""
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from nanoquant.utils.data_utils import get_test_loaders  # noqa: E402
from nanoquant.utils.load_utils import load_compressed_model  # noqa: E402

T = 512


def bits(t):
    return t.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)


def main(model_dir, ckpt, out_dir, big_dir):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(big_dir, exist_ok=True)
    _, wt = get_test_loaders("wikitext2", seqlen=2048, model_name=model_dir)
    ids = wt.input_ids[:, :T + 1]
    qm = load_compressed_model(model_dir, ckpt, 2048, "cuda").cuda().eval()
    head = qm.lm_head
    cap = {}
    h = head.register_forward_hook(lambda mod, inp, out: cap.update(h=inp[0][0].detach(), logits=out[0].detach()))
    with torch.no_grad():
        qm(ids[:, :T].cuda(), use_cache=False)
    h.remove()
    hid, logits = cap["h"], cap["logits"]
    W = head.weight.detach()
    assert hid.dtype == torch.bfloat16 and W.dtype == torch.bfloat16, (hid.dtype, W.dtype)
    with torch.no_grad():
        l32 = hid.float() @ W.float().t()
    np.savez_compressed(os.path.join(out_dir, "lm_head_in.npz"), h_bf16bits=bits(hid),
                        labels=ids[0, 1:T + 1].numpy().astype(np.int64),
                        argmax_torch=logits.float().argmax(-1).cpu().numpy(), argmax_fp32=l32.argmax(-1).cpu().numpy())
    np.save(os.path.join(big_dir, "lm_head_bf16bits.npy"), bits(W))
    agree = (logits.float().argmax(-1) == l32.argmax(-1)).float().mean().item()
    acc = (l32.argmax(-1).cpu() == ids[0, 1:T + 1]).float().mean().item()
    print(f"h {tuple(hid.shape)}, W {tuple(W.shape)}; bf16 vs fp32 argmax agree {agree:.4f}; next-token top-1 {acc:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
