# G2: Number-format spec for one low-rank sign linear

This file is the reference for every unit in P2 (U1–U4). The executable version is `lowrank_golden.py`, which the cocotb tests import. If this text and that code ever disagree, the code wins, and this file gets fixed.

```
y = s_post ⊙ ( U · ( V · ( s_pre ⊙ x ) ) )      V: R×IN ±1,  U: OUT×R ±1,  x / s_pre / s_post: bf16,  no s_mid
```

## 1. The rule that makes the hardware simple: every scale is a power of two

A bf16 number is `(-1)^s · M · 2^E`, with M an 8-bit integer (hidden bit included). If every scale is a power of two, then:

- **bf16 → fixed point** is a shift of M (no multiplier, no divider);
- **fixed point → bf16** is a leading-zero count, a shift and an exponent add;
- the integer part in between (both GEMVs) is **exact**. Integer additions never round, so the order of additions doesn't matter. That's why the RTL can be pipelined freely and still match bit for bit.

There are exactly **two roundings** in the whole linear, at stage a and stage e. Both use round-to-nearest, ties-to-even (RNE).

## 2. The stages

| Stage | What happens | Exact? | Hardware |
|---|---|---|---|
| a | `p_i = x_i · s_pre_i` → shared exponent → `q_i` integer lanes | rounding #1 | 8×8-bit significand multiply, exponent max, shifter |
| b | `z_k = Σ_i V_ki · qw_i` (GEMV#1) | exact | U1: conditional negate + adder tree + word accumulator |
| c | `s_mid` | — | absent in NanoQuant's default (`admm_type nanoquant`); the golden model has no s_mid |
| d | `y_j = Σ_k U_jk · z_k` (GEMV#2) | exact | U2: conditional negate + accumulators |
| e | `out_j = bf16( s_post_j · y_j · 2^e_z )` | rounding #2 | |y|×8-bit multiply, leading-zero count, RNE |

### Stage a: input quantization (`stage_a`)

1. `p_i = x_i · s_pre_i`. The significands multiply to `P_i = Mx·Ms` (16 bits) with exponent `Ep_i = Ex + Es`. This is exact.
2. `lg_i = floor(log2 |p_i|) = bitlen(P_i) − 1 + Ep_i`, which is the exponent of the product.
3. Exponent per group: `e_g = max_{i∈g} lg_i − (XW − 2)`. This puts the group's largest value in `[2^(XW−2), 2^(XW−1))`.
4. Range limit (grouped formats only): `e_top = max_g e_g`, `e_g ← max(e_g, e_top − DZ)`. Tiny groups are coarsened so that later alignment never shifts by more than DZ.
5. `q_i = sign_i · min( RNE(P_i · 2^(Ep_i − e_g)), 2^(XW−1) − 1 )`. The clamp acts only when the largest value rounds up to exactly `2^(XW−1)`, an error of ≤ 1 LSB. Lanes are symmetric (−127…127 / −32767…32767), so a conditional negate never overflows.
6. Alignment: `e_z = e_top − DZ` and `qw_i = q_i << (e_g − e_z)`. The shift is between 0 and DZ. For a single group (F8, F16), DZ = 0 and `qw = q`.

The hardware needs **one pass over the vector to find the exponents before emitting any q**. x is on chip (≤ 9728 elements), so that is two passes over a local buffer, not a DDR cost.

### Stages b and d: the two GEMVs (`gemv_signs`)

`z = V · qw` and `y = U · z`, all integer, exact, with no saturation. The widths below are worst-case bounds, so overflow is impossible by construction. **z is not requantized.** Requantizing would need either a pass over all of z, which is a barrier between the GEMVs, or a loose static bound. It isn't needed: z costs a few extra adder bits, and V rows run `D` records ahead of U columns with no barrier.

In F8X the hardware sums each group of 32 int8 lanes first (13-bit sums), then shifts each group sum by `e_g − e_z` and adds across groups. Integer addition is associative, so this equals `Σ V·qw` bit for bit.

### Stage e: back to bf16 (`stage_e`, `to_bf16`)

`mag = |y_j| · M_post` (exact integer, ≤ 50 bits). Then `sign = sign(y_j) xor s_post sign`, and `out = (−1)^sign · mag · 2^(e_z + E_post)` rounded **once** to bf16 (RNE on the 8 leading significant bits; a rounding carry to 256 renormalises). y = 0 gives **+0**. The result must be a normal bf16; the golden model asserts it. Inputs must not be inf/NaN.

## 3. The formats

| Name | XW | Group | DZ | Role |
|---|---|---|---|---|
| **F16** | 16 | whole vector | 0 | the "bf16-quality" implementation (int16 lanes) |
| **F8X** | 8 | 32 (MX-style) | 8 | **the int8 implementation** |
| F8 | 8 | whole vector | 0 | reference only, rejected (see §4) |

## 4. Measured error (5 real layers, Qwen3-1.7B NanoQuant 1.0-bit, 512 wikitext2 tokens)

Relative L2 error of the bf16 output vs fp32 math (`golden_eval.json`). "worst" is the worst single token.

| Layer | GPU bf16 (PyTorch) | bf16(fp32 math) = floor | **F16** | **F8X** | F8 |
|---|---|---|---|---|---|
| L0 q_proj | 0.28% (0.34) | 0.17% (0.19) | 0.17% (0.19) | 0.41% (0.65) | 0.88% (2.3) |
| L0 k_proj | 0.26% (0.35) | 0.17% (0.19) | 0.17% (0.19) | 0.40% (0.71) | 0.86% (2.5) |
| L0 gate_proj | 0.30% (0.34) | 0.17% (0.18) | 0.17% (0.18) | 0.52% (0.73) | 1.42% (2.8) |
| L3 down_proj (outliers) | 0.28% (0.52) | 0.17% (0.19) | 0.17% (0.20) | 0.41% (2.3) | 2.31% (**26.7**) |
| L27 down_proj | 0.29% (0.46) | 0.17% (0.24) | 0.17% (0.24) | 0.43% (1.2) | 2.58% (11.2) |

Worst-token values in brackets, in %.

- **F16 hits the floor**, which is just rounding the exact answer to bf16. It is better than the GPU, which rounds at every step.
- **F8X costs about 1.5× the GPU's error** and stays ≤ 2.3% on the worst outlier token.
- **F8 is rejected**: a single exponent per vector can't handle the massive-activation tokens (27% on one token).
- F8X sweep (L0 gate, L3 down, L27 down): DZ = 6, 8 and 12 give identical errors and DZ = 4 is slightly worse, so DZ = 8 keeps a 2-bit margin. Group 16 is about 20% more accurate than 32, and group 64 about 25% less; 32 is kept (the OCP MX standard, half the exponent storage of 16).
- Whether these single-linear errors matter end-to-end is decided by perplexity in G6.

## 5. Worst-case widths (signed bits)

`lane` = aligned input lane `qw`, `z` = GEMV#1 result, `y` = GEMV#2 accumulator. **F8X and F16 have the same widths after alignment**: both lanes are 16 bits, F8X because of 8 + DZ. So GEMV#2 (U2) is identical hardware in both implementations. The int8-vs-int16 difference is confined to stage a and the first 5 levels of the U1 adder tree (within groups of 32).

| Model | Linear | IN | OUT | R (per slice R/4) | lane / z / y (full R) | y per slice | words per record (V + U) |
|---|---|---|---|---|---|---|---|
| 1.7B | q, o | 2048 | 2048 | 992 (248) | 16 / 27 / 37 | 35 | 4 + 4 |
| 1.7B | k, v | 2048 | 1024 | 640 (160) | 16 / 27 / 37 | 35 | 4 + 2 |
| 1.7B | gate, up | 2048 | 6144 | 1504 (376) | 16 / 27 / 38 | 36 | 4 + 12 |
| 1.7B | down | 6144 | 2048 | 1504 (376) | 16 / 29 / 40 | 38 | 12 + 4 |
| 4B | q | 2560 | 4096 | ≤1576 (394) | 16 / 28 / 38 | 36 | 5 + 8 |
| 4B | k, v | 2560 | 1024 | ≤732 (183) | 16 / 28 / 37 | 35 | 5 + 2 |
| 4B | o | 4096 | 2560 | ≤1576 (394) | 16 / 28 / 39 | 37 | 8 + 5 |
| 4B | gate, up | 2560 | 9728 | ≤2027 (507) | 16 / 28 / 39 | 37 | 5 + 19 |
| 4B | down | 9728 | 2560 | ≤2027 (507) | 16 / 30 / 41 | 39 | 19 + 5 |

The 4B ranks are upper bounds at 1.0 bpw (R ≤ IN·OUT/(IN+OUT)). The values actually reached on real data are much smaller (z ≤ 22, y ≤ 29 bits), but the RTL uses the worst case so it can't overflow.

**RTL parameters fixed by this table** (one setting for both models): `ZW = 30`, per-slice accumulator `ACCW = 40`, cross-slice sum (L6) `42` bits. Stage e takes a 42-bit y.

## 6. What the RTL tests compare

Every intermediate in `linear()` is an exact integer, so each unit is checked on its own: U1 against `z`, U2 against `y`, U3 against `q`/`out`, and U4 against `out`. Each check is bit-for-bit.
