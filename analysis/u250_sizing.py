"""Decode-time byte / adder budget for Qwen3 models on an Alveo U250 (DDR4, 4 SLRs).

Rank formula = NanoQuant plain (no residual), as in hw_sizing.json:
  r = floor32((a*b*bpw - 16*(a+b)) / (a+b)),  bits = r*(a+b) + 16*(a+b)   (s_pre + s_post in 16 bit)
Every byte stream below is read once per generated token (batch 1), so
tok/s ceiling = usable bandwidth / bytes per token.
Board figures are datasheet / user-measured values; verify before relying on them.
"""
import json, os

QWEN3 = {  # hidden, intermediate, layers, q heads, kv heads (head_dim 128, vocab 151936)
    "Qwen3-1.7B": (2048, 6144, 28, 16, 8),
    "Qwen3-4B": (2560, 9728, 36, 32, 8),
    "Qwen3-8B": (4096, 12288, 36, 32, 8),
    "Qwen3-14B": (5120, 17408, 40, 40, 8),
}
V, HD, CTX, K_RESCORE = 151936, 128, 2048, 64
BW = {"1 DDR ch (14.5 GB/s)": 14.5e9, "4 DDR ch (58 GB/s)": 58e9}
ONCHIP_PIN_MB = 40          # of ~54 MB U250 SRAM (11.8 BRAM + 45 URAM); rest for buffers/shell
CLK = 300e6

def linears(d, ff, h, kvh):
    q, kv = h * HD, kvh * HD   # (in, out)
    return [(d, q), (d, kv), (d, kv), (q, d), (d, ff), (d, ff), (ff, d)]

def rank(a, b, bpw):
    return max(int((a * b * bpw - 16 * (a + b)) / (a + b)) // 32 * 32, 32)

out = {}
for name, (d, ff, L, h, kvh) in QWEN3.items():
    m = {"params_body_G": sum(a * b for a, b in linears(d, ff, h, kvh)) * L / 1e9}
    m["scales_MB"] = sum(16 * (a + b) for a, b in linears(d, ff, h, kvh)) * L / 8 / 1e6
    lm = V * d
    m["lm_MB"] = {"bf16": lm * 2 / 1e6, "int4_g128": lm * (0.5 + 2 / 128) / 1e6,
                  "V4_signs+K": (lm / 8 + V * 2 + K_RESCORE * d * 2) / 1e6}
    kv_vals = 2 * kvh * HD * L * CTX
    m["kv_MB_ctx2048"] = {"bf16": kv_vals * 2 / 1e6, "int4": kv_vals * (0.5 + 2 / 128) / 1e6}
    m["bf16_model_GB"] = (m["params_body_G"] * 2e9 + lm * 2 * 2) / 1e9  # untied worst case
    m["bpw"] = {}
    for bpw in (0.55, 1.0):
        bits = adds = 0
        for a, b in linears(d, ff, h, kvh):
            r = rank(a, b, bpw)
            bits += r * (a + b) + 16 * (a + b)
            adds += r * (a + b)
        body = bits * L / 8 / 1e6
        sc = {
            "A plan-as-written (bf16 lm_head, bf16 KV)": body + m["lm_MB"]["bf16"] + m["kv_MB_ctx2048"]["bf16"],
            "B step-1 formats (int4 lm_head, int4 KV)": body + m["lm_MB"]["int4_g128"] + m["kv_MB_ctx2048"]["int4"],
            "C B + V4 sign-pass lm_head": body + m["lm_MB"]["V4_signs+K"] + m["kv_MB_ctx2048"]["int4"],
        }
        sc["D C + 40 MB pinned on chip"] = sc["C B + V4 sign-pass lm_head"] - ONCHIP_PIN_MB
        tps = {s: {bw: bwv / (mb * 1e6) for bw, bwv in BW.items()} for s, mb in sc.items()}
        best = tps["D C + 40 MB pinned on chip"]["4 DDR ch (58 GB/s)"]
        m["bpw"][bpw] = {
            "body_MB": body, "body_adds_G": adds * L / 1e9,
            "MB_per_token": sc, "tok_s": tps,
            # +/-1 add lanes needed to keep up at the best tok/s (body + V4 sign pass)
            "adder_lanes_at_best": (adds * L + lm) * best / CLK,
        }
    out[name] = m

p = os.path.join(os.path.dirname(__file__), "u250_sizing.json")
json.dump(out, open(p, "w"), indent=1)

for name, m in out.items():
    print(f"\n{name}: body params {m['params_body_G']:.2f} G, bf16 model {m['bf16_model_GB']:.1f} GB, "
          f"scales {m['scales_MB']:.1f} MB, lm_head MB {({k: round(v) for k, v in m['lm_MB'].items()})}, "
          f"KV@2k MB {({k: round(v) for k, v in m['kv_MB_ctx2048'].items()})}")
    for bpw, x in m["bpw"].items():
        print(f"  {bpw} bpw: body {x['body_MB']:.0f} MB, adders needed {x['adder_lanes_at_best']:.0f}")
        for s, mb in x["MB_per_token"].items():
            t = x["tok_s"][s]
            print(f"    {s:44s} {mb:7.0f} MB/tok  " + "  ".join(f"{k}: {v:6.1f}" for k, v in t.items()))
