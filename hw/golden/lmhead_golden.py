"""G7: bit-exact golden model of the V4 lm_head (FINAL PLAN step 2: "V4 vocabulary scoring, streaming top-K").

The lm_head is the biggest single matrix (151,936 x 2,048 for Qwen3-1.7B, 622 MB in bf16). V4 streams it at 4 bits
and fetches only K rows at 8 bits:
  1. first pass  score_r = a_r * P4_r,  P4_r = sum_i w4_ri * q_i (exact integer)   int4 rows (148 MB) + 8-bit row scale
                 q = F16 lanes of h (stage a with s_pre = 1); row step d_r = a_r * 2^Ea ~ max|W_r| / 7, w4 = RNE(W / d_r)
  2. top-K       the K best rows by (score descending, row index ascending): the streaming top-K unit (O1)
  3. rescore     exact logit of each candidate with an int8 copy of its row: P8_c = sum_i w8_ci * q_i (exact integer),
                 value_c = P8_c * Ms_c * 2^Es_c where the row scale s_c = max|W_c| / 127 is a bf16 (Ms, Es)
  4. argmax      over the K candidates by (value descending, row index ascending), compared exactly (O2)
The hardware splits the rows over the 4 DDR channels, each with its own steps 1-4, and takes the best of the 4 winners
(v4_token_nch).
E7 (v4_sweep.py, 512 real tokens): a 1-bit sign first pass finds the fp32 argmax in its top 64 only 22% of the time,
int2 95%, int4 100%. So the first pass is int4; K = 64 rows x 2 KB are fetched for step 3.

Data: <data_dir>/lm_head_in.npz (export_lmhead.py) and <big_dir>/lm_head_bf16bits.npy (the 622 MB weight).
prepare() caches the derived arrays in <big_dir>: w4 (packed nibbles), a, Ea, row-scale bf16 bits, w8.
CLI: python hw/golden/lmhead_golden.py hw/golden/data/qwen3-1.7b-nq-1.0 C:/Users/konst/nq_runs/hw_data
     -> recall@K of the first pass and top-1 agreement of V4 vs fp32 math, written to lmhead_eval.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowrank_golden as G  # noqa: E402

ONE = 0x3F80                  # bf16 1.0: s_pre of the lm_head's stage a
F16 = G.FORMATS["F16"]
H_LANES = 512                 # sign-pass word: 512 signs
R_LANES = 64                  # rescore word: 64 int8 weights


def _f32_to_bf16_bits(f):
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def prepare(big_dir):
    """Derive (once) and load the V4 arrays: w4 (V, H/2) packed nibbles (element i in bits 4i..4i+3, two's complement),
    a (V,) uint8, Ea, sbits (V,) bf16 row scales of w8, w8 (V, H) int8 (memory-mapped)."""
    out = os.path.join(big_dir, "lm_head_v4b")
    if not os.path.exists(out + "_w8.npy"):
        Wb = np.load(os.path.join(big_dir, "lm_head_bf16bits.npy"), mmap_mode="r")
        V, H = Wb.shape
        amax = np.empty(V, np.float64)
        for r0 in range(0, V, 8192):
            amax[r0:r0 + 8192] = np.abs(G.bf16_to_f32(np.asarray(Wb[r0:r0 + 8192])).astype(np.float64)).max(1)
        assert np.all(amax > 0), "all-zero lm_head row"
        Ea = int(np.ceil(np.log2((amax.max() / 7) / 255)))
        a = np.clip(np.rint(amax / 7 / 2.0 ** Ea), 1, 255).astype(np.uint8)
        w4 = np.empty((V, H // 2), np.uint8)
        sbits = np.empty(V, np.uint16)
        w8 = np.lib.format.open_memmap(out + "_w8.npy", "w+", np.int8, (V, H))
        for r0 in range(0, V, 8192):
            Wf = G.bf16_to_f32(np.asarray(Wb[r0:r0 + 8192])).astype(np.float64)
            d = a[r0:r0 + 8192].astype(np.float64)[:, None] * 2.0 ** Ea
            n = (np.clip(np.rint(Wf / d), -7, 7).astype(np.int64) & 0xF).astype(np.uint8)
            w4[r0:r0 + 8192] = n[:, 0::2] | (n[:, 1::2] << 4)
            sb = _f32_to_bf16_bits((amax[r0:r0 + 8192] / 127).astype(np.float32))
            sbits[r0:r0 + 8192] = sb
            w8[r0:r0 + 8192] = np.clip(np.rint(Wf / G.bf16_to_f32(sb)[:, None]), -127, 127).astype(np.int8)
        w8.flush()
        np.savez(out + "_small.npz", w4=w4, a=a, Ea=Ea, sbits=sbits)
    s = np.load(out + "_small.npz")
    return {"w4": s["w4"], "a": s["a"], "Ea": int(s["Ea"]), "sbits": s["sbits"],
            "w8": np.load(out + "_w8.npy", mmap_mode="r")}


def unpack_w4(packed):
    """(n, H/2) packed nibbles -> (n, H) int8 in -7..7."""
    lo = (packed & 0xF).astype(np.int8)
    hi = (packed >> 4).astype(np.int8)
    w = np.empty((packed.shape[0], packed.shape[1] * 2), np.int8)
    w[:, 0::2], w[:, 1::2] = lo, hi
    return np.where(w > 7, w - 16, w).astype(np.int8)


def quantize_h(h_bits):
    """h (..., H) bf16 bits -> F16 lanes q (stage a with s_pre = 1)."""
    q, _, _, _ = G.stage_a(h_bits, np.full(h_bits.shape[-1], ONE, np.uint16), F16)
    return q


def first_scores(q, w4, a, rows=None, chunk=8192):
    """q (T, H) lanes; w4 (V, H/2) packed. Returns P4 (T, n) and score = P4 * a (T, n), exact int64."""
    rows = np.arange(w4.shape[0]) if rows is None else np.asarray(rows)
    q = np.atleast_2d(q).astype(np.float64)
    P = np.empty((q.shape[0], len(rows)), np.int64)
    for c0 in range(0, len(rows), chunk):
        P[:, c0:c0 + chunk] = np.rint(q @ unpack_w4(w4[rows[c0:c0 + chunk]]).astype(np.float64).T).astype(np.int64)
    return P, P * a[rows].astype(np.int64)[None, :]


def topk(score, idx, K):
    """Indices into `score` of the K best entries by (score desc, idx asc), best first."""
    order = np.lexsort((idx, -score))
    return order[:K]


def rescore_values(q, w8_rows, sbits):
    """Exact candidate logits as (P*Ms, Es) pairs: value = PM * 2^Es (up to the common factor 2^e_x)."""
    P = np.rint(w8_rows.astype(np.float64) @ q.astype(np.float64)).astype(np.int64)
    _, Ms, Es = G.bf16_fields(sbits)
    sgn = np.where((sbits >> 15) & 1, -1, 1)
    return [int(p) * int(m) * int(s) for p, m, s in zip(P, Ms, sgn)], [int(e) for e in Es], P


def best(PM, Es, idx):
    """Position of the exact maximum of PM * 2^Es; ties -> smaller idx."""
    e0 = min(Es)
    vals = [pm << (e - e0) for pm, e in zip(PM, Es)]
    return min(range(len(vals)), key=lambda k: (-vals[k], int(idx[k])))


def v4_token(q, prep, K, rows=None):
    """Full V4 for one token. Returns dict with candidate rows (best first), their scores, and the chosen row."""
    rows = np.arange(prep["w4"].shape[0]) if rows is None else np.asarray(rows)
    z, sc = first_scores(q[None], prep["w4"], prep["a"], rows)
    sel = topk(sc[0], rows, K)
    cand = rows[sel]
    PM, Es, P = rescore_values(q, np.asarray(prep["w8"][np.sort(cand)])[np.argsort(np.argsort(cand))],
                               prep["sbits"][cand])
    b = best(PM, Es, cand)
    return {"cand": cand, "score": sc[0, sel], "P4": z[0, sel], "PM": PM, "Es": Es, "P": P, "best": int(cand[b])}


def v4_token_nch(q, prep, K, nch, rows=None):
    """V4 split over nch channels (rtl/lm_head.sv): channel c scans the rows r with r % nch == c and keeps its own K
    best; the token is the exact best of the channel winners. Returns {"best", "ch": the channels' v4_token dicts}.
    With nch > 1 more rows are rescored (nch * K, always including the K best of the whole vocabulary), so the choice
    can differ from v4_token's only by a candidate with a higher exact value."""
    rows = np.arange(prep["w4"].shape[0]) if rows is None else np.asarray(rows)
    ch = [v4_token(q, prep, K, rows[rows % nch == c]) for c in range(nch)]
    w = [int(np.nonzero(r["cand"] == r["best"])[0][0]) for r in ch]
    ids = [r["best"] for r in ch]
    return {"best": ids[best([r["PM"][i] for r, i in zip(ch, w)], [r["Es"][i] for r, i in zip(ch, w)], ids)], "ch": ch}


def evaluate(data_dir, big_dir, Ks=(1, 4, 16, 64, 256)):
    prep = prepare(big_dir)
    d = np.load(os.path.join(data_dir, "lm_head_in.npz"))
    q = quantize_h(d["h_bf16bits"])
    T = q.shape[0]
    _, sc = first_scores(q, prep["w4"], prep["a"])
    V = sc.shape[1]
    idx = np.arange(V)
    ref = d["argmax_fp32"]
    rank_of_ref = np.array([(sc[t] > sc[t, ref[t]]).sum() + ((sc[t] == sc[t, ref[t]]) & (idx < ref[t])).sum()
                            for t in range(T)])
    res = {"tokens": int(T), "vocab": int(V), "Ea": prep["Ea"],
           "recall_at_K": {int(K): float((rank_of_ref < K).mean()) for K in Ks},
           "rank_of_fp32_argmax": {"median": float(np.median(rank_of_ref)), "p99": float(np.percentile(rank_of_ref, 99)),
                                   "max": int(rank_of_ref.max())}}
    # plain int8 GEMV over the whole vocab = V4 with K = vocab (upper bound of the rescore stage)
    w8 = prep["w8"]
    P_all = np.empty((T, V), np.float64)
    for r0 in range(0, V, 8192):
        P_all[:, r0:r0 + 8192] = q.astype(np.float64) @ np.asarray(w8[r0:r0 + 8192]).astype(np.float64).T
    logit8 = P_all * G.bf16_to_f32(prep["sbits"]).astype(np.float64)[None, :]
    res["int8_full_gemv_top1_agree_fp32"] = float((logit8.argmax(1) == ref).mean())
    res["v4_top1_agree_fp32"] = {}
    res["v4_next_token_acc"] = {}
    for K in (4, 16, 64):
        picks = []
        for t in range(T):
            sel = topk(sc[t], idx, K)
            c = idx[sel]
            l8 = logit8[t, c]
            picks.append(int(c[np.lexsort((c, -l8))[0]]))
        picks = np.array(picks)
        res["v4_top1_agree_fp32"][int(K)] = float((picks == ref).mean())
        res["v4_next_token_acc"][int(K)] = float((picks == d["labels"]).mean())
    res["gpu_bf16_top1_agree_fp32"] = float((d["argmax_torch"] == ref).mean())
    res["fp32_next_token_acc"] = float((ref == d["labels"]).mean())
    json.dump(res, open(os.path.join(data_dir, "lmhead_eval.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2])
