"""Memory images for the "The capital of France is" -> " Paris" test in the Vivado simulator (accel_paris_tb.sv,
lmhead_paris_tb.sv).

    python3 paris_data.py <hidden.npz> <big_dir> <out_dir> [<tokenizer.json>]

What is real: the token ids, the Qwen3-1.7B embedding and lm_head rows, the final norm, the RoPE table, and the hidden
state Qwen3-1.7B itself reaches on this prompt (hidden.npz: ids, h_last = the last token's hidden state before the final
norm, order = all tokens by logit).
What is NOT real: the model has ONE layer and its +-1 factors are those of <big_dir>/layer_L0.npz (random on a machine
without the NanoQuant checkpoint). The output scales of its last linear (down_proj s_post) are set so that this layer,
computed bit by bit as the hardware does, ends on h_last. So the test shows that the hardware computes what it is told
to, not that the trained model knows the answer.
The vocabulary is cut to NV tokens: the prompt's and the best scored ones, so " Paris" has to beat its closest rivals.
The choice over all 151,936 tokens is computed here too, as a check on that cut."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "golden"))
import accel_golden as AG  # noqa: E402
import images  # noqa: E402
import layer_golden as LG  # noqa: E402
import lmhead_golden as LH  # noqa: E402
import packer as P  # noqa: E402

# must match accel_paris_tb.sv
NV, K, PMAX, KVBASE, AUXBASE, IOW, OCN = 1152, 64, 64, 24576, 32768, 122880, 7
R = [576, 640, 192, 8]
F16 = LG.G.FORMATS["F16"]
f32 = lambda b: LG.G.bf16_to_f32(np.asarray(b)).astype(np.float64)  # noqa: E731


def steer(W, final_h, emb, inv_freq):
    """Set down_proj's output scales so that the last prompt token leaves the layer with final_h."""
    cache = LG.new_cache()
    W["down"]["so"] = np.full(2048, LG.ONE, np.uint16)
    for pos, h in enumerate(emb):
        _, t = LG.decoder_layer(h, W, cache, *LG.rope_row(inv_freq, pos), F16)
    raw, need = f32(t["dn"]), final_h.astype(np.float64) - f32(t["h1"])
    W["down"]["so"] = LG.f32_to_bf16(np.where(raw == 0, 1.0, need / np.where(raw == 0, 1.0, raw)))


def words(path, rows, digits):
    Path(path).write_text("\n".join(f"{int(r):0{digits}x}" for r in rows) + "\n", encoding="ascii", newline="\n")


def main(hidden, big, out, tok=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hd, g = np.load(hidden), np.load(f"{big}/model_global.npz")
    ids = [int(i) for i in hd["ids"]]
    S = list(dict.fromkeys(ids + [int(i) for i in hd["order"]]))[:NV]
    S = np.array(sorted(S), np.int64)
    prompt = [int(i) for i in np.searchsorted(S, ids)]
    emb, sp = AG.reduced_lmhead(big, S)
    W = LG.unpack_layer(f"{big}/layer_L0.npz")
    steer(W, hd["h_last"], emb[prompt], g["inv_freq"])
    trace = []
    got = AG.generate([W], g["final_norm"], g["inv_freq"], emb, sp, prompt, 1, (1 << 18) - 1, K, PMAX, F16, trace)[0]
    q = LH.quantize_h(trace[0][None])[0]
    full = LH.v4_token_nch(q, LH.prepare(str(big)), K, 4)["best"]
    print(f"prompt {ids}; golden answer: Qwen id {S[got]} (row {got} of {NV}); over the full vocabulary: {full}")
    assert S[got] == full == hd["order"][0], "the cut vocabulary changes the answer"

    for c in range(4):                                       # DDR banks, as the host would fill them
        img = dict(enumerate(images.split_blob(images.weight_blob([W], c), OCN)))
        assert max(img) < KVBASE
        AG.aux_image(c, AUXBASE, emb, sp, g["inv_freq"], PMAX, img)
        assert max(img) < IOW
        if c == 0:
            off = [0, R[0], R[0] + R[1], R[0] + R[1] + R[2]]
            for a, w in images.param_words([W], g["final_norm"], 1):
                img[IOW + off[a >> 16] + (a & 0xFFFF)] = w
            img[IOW + sum(R)] = sum(t << (32 * j) for j, t in enumerate(prompt))
        images.write_hex(out / f"ddr{c}.hex", img)
    # testbench tables: [prompt length, expected row, prompt rows ...], and per row its Qwen id and its text
    words(out / "run.hex", [len(prompt), got] + prompt + [0] * (14 - len(prompt)), 8)
    words(out / "vocab_id.hex", S, 8)
    if tok:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(tok)
        t = t.compile() if hasattr(t, "compile") else t
        txt = [t.decode([int(i)]) for i in S]
    else:
        txt = [f"id {i}" for i in S]
    txt = ["".join(ch if 32 <= ord(ch) < 127 else "?" for ch in s)[:16].ljust(16) for s in txt]
    words(out / "vocab_txt.hex", [int.from_bytes(s.encode("ascii"), "big") for s in txt], 32)
    # lm_head alone (lmhead_paris_tb.sv): its input, and per channel the int4 rows + scales and the int8 rows + scales
    words(out / "lm_x.hex", [P.ulanes_to_int(trace[0][32 * b:32 * b + 32], 16) for b in range(64)], 128)
    for c in range(4):
        r = range(c, NV, 4)
        words(out / f"lm_p{c}.hex", [P.word_to_int(sp["w4"][i][64 * j:64 * j + 64]) for i in r for j in range(16)], 128)
        words(out / f"lm_a{c}.hex", [sp["a"][i] for i in r], 2)
        words(out / f"lm_r{c}.hex", [P.word_to_int(sp["w8"][i].view(np.uint8)[64 * j:64 * j + 64]) for i in r for j in range(32)], 128)
        words(out / f"lm_s{c}.hex", [sp["sbits"][i] for i in r], 4)
    print(f"images in {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
