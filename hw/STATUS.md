# HDL status board: what exists, how far it is verified, and how much I trust it

Last updated: **2026-12-14**. `PROGRESS.md` is the plan and the dated log; this file is the one-page answer to
"what is built, what is proven, and what could still bite". Update it whenever a test, mutant or synthesis result
changes something (see "How to update" at the end).

## Bottom line (my read)

- **Functionally, the whole decode accelerator exists in RTL and runs end to end in simulation.** Prompt ids go in,
  and the chip produces bit-exact next-token ids for a reduced real model (2 real Qwen3-1.7B layers, 1,024-token
  vocabulary). This works both on the simple DDR model and behind the real board interfaces (AXI4-Lite control +
  4 AXI4 masters) on memory models that stall, interleave and delay writes at random.
- **What "verified" means here:** the RTL matches the Python golden models **bit for bit**, on real checkpoint
  data, under back-pressure. The tests have teeth: all 40 planted bugs (mutants) are caught.
  It does **not** yet mean that the design is accurate enough as a model (no perplexity through the bit-exact
  chain), that it meets timing, or that it fits.
- **Biggest unknowns, in the order I'd worry about them:**
  1. **Timing and area (no Vivado yet).** 4 slices spread over 4 SLRs, 512-lane adder trees, and the slice
     exchange crossing dies at 300 MHz. Every performance number assumes 300 MHz.
  2. **The full-vocabulary lm_head isn't split over the 4 channels.** On one channel the int4 rows cost ≈11 ms per
     token, against ≈3.1 ms for all 28 layers. This is the main architectural item still open.
  3. **Accuracy at model level.** A G6 layer has 1.3% median error vs float64 math, about 2× the GPU's bf16 layer
     (0.6–0.8%). At token 0, where attention sees only one token, it is 0.5–0.7%, the same as the GPU, so the
     extra error comes in with attention over several tokens (int8 K/V is the likely source; not isolated yet).
     That's probably fine, but only a perplexity run will tell.
  4. **Verilator is 2-state and zero-initializes.** A register that is missing a reset can look correct in sim and
     fail on silicon. A run with `--x-initial unique --x-assign unique` and several seeds is cheap insurance.
  5. **Long contexts are untested in RTL.** The KV paths were simulated only up to position 40 (unit test) and 17
     (integrated); PMAX is 2048.

Legend: ✅ done and passing · 🟡 partial · ⬜ not done · ➖ not applicable.
Confidence = my judgement that the unit will work as intended on the board once it synthesizes (H / M / L).

---

## 1. RTL modules (`hw/rtl/`, 36 files + board top, ≈5.9k lines)

### Datapath of one linear (FINAL PLAN step 2, stages a–e)

| Module | Role | Made + lint | Unit test (bit-exact) | In integrated sims | Mutants | Synth | Conf. | Notes / risks |
|---|---|---|---|---|---|---|---|---|
| `sync_fifo` | FIFO used everywhere | ✅ | ✅ (through every test) | ✅ | 1 ✅ | ⬜ | H | plain array; the 128 × 512-bit return FIFOs in `axi_bridge` (13 of them) must land in BRAM/URAM: check in synthesis |
| `addtree_pipe` | pipelined adder tree | ✅ | ✅ (U1) | ✅ | 1 ✅ | ⬜ | H | |
| `sign_addtree` (U1) | ±x adder tree, group shifts, z FIFO | ✅ | ✅ F16 + F8X, real vectors | ✅ | 4 ✅ | ⬜ | H | 512 lanes per cycle is the timing hot spot |
| `sign_accum` (U2) | per-lane y += ±z | ✅ | ✅ NW 1/2/4/12/19 | ✅ | 5 ✅ | ⬜ | H | 40-bit accumulators; fine |
| `in_quant` (U3a) | bf16 → int lanes (stage a) | ✅ | ✅ F16 + F8X | ✅ | 1 ✅ | ⬜ | H | Assertion bug fixed 2026-12-03 (GROUP = 0) |
| `out_conv` (U3e) | y·s_post → bf16 (stage e) | ✅ | ✅ | ✅ | ⬜ | ⬜ | H | no mutant of its own yet; the L7 bit-exactness covers it |
| `lowrank_slice` (U4) | one slice of the fused rank-1 engine | ✅ | ✅ (via U4) | ✅ ×4 in L7 | (via U1/U2) | ⬜ | H | |
| `lowrank_linear` (U4) | single-slice wrapper | ✅ | ✅ k_proj full rank, down_proj slice | ➖ | ➖ | ➖ | H | test wrapper only; the integrated design uses 4 × `lowrank_slice` + `slice_reduce` |
| `slice_reduce` (L6) | sum of the 4 slices' partial y | ✅ | ✅ | ✅ | 1 ✅ | ⬜ | H | the SLR-crossing point: timing risk, not logic |

### Layer units (FINAL PLAN steps 2 and 4)

| Module | Role | Made + lint | Unit test | In integrated sims | Mutants | Synth | Conf. | Notes / risks |
|---|---|---|---|---|---|---|---|---|
| `bf16_pkg` | shared bf16 helpers | ✅ | ✅ (L1–L5) | ✅ | 1 ✅ | ⬜ | H | |
| `rmsnorm` (L1) | layer norms, final norm, q/k norms | ✅ | ✅ N = 2048 and 128 | ✅ | 1 ✅ | ⬜ | H | |
| `rope` (L2) | rotary embedding | ✅ | ✅ | ✅ | 1 ✅ | ⬜ | H | |
| `fwht` (L3) | Hadamard + int8 KV quantizer + inverse | ✅ | ✅ | ✅ | 1 ✅ | ⬜ | H | |
| `ew_bf16` (L5) | skip-add, SiLU·mul | ✅ | ✅ OP 0 / OP 1 (every bf16 gate value swept) | ✅ | 1 ✅ | ⬜ | H | σ table: 1025 entries |
| `attn_head` (L4) | one KV head, online softmax | ✅ | ✅ KW = VW = 8 and 4, real layers, T ≤ 512 | ✅ ×4 | 3 ✅ | ⬜ | H | exp2 table + restoring divider (18 cycles per head): watch timing |
| `kv_cache` (L4) | KV addressing in DDR, per channel | ✅ | ✅ positions 0–40, preloaded image | ✅ (pos ≤ 17) | 3 ✅ | ⬜ | M | **no test near PMAX** (an 8,320-word burst at 2k); test loops got cycle limits 2026-12-03 |
| `buf_reader` | streams on-chip buffers | ✅ | ⬜ (no own test) | ✅ (L7) | ⬜ | ⬜ | M-H | covered only through L7 bit-exactness |
| `decoder_layer` (L7) | one full layer on 4 slices | ✅ NL = 2 and 28 | ✅ real layers 0–1, positions 0–2 and 16–17, BW 1.0 and 0.755 | ✅ (O5, B1) | 1 ✅ | ⬜ | M-H | only NL = 2 / PMAX = 64 simulated; complex control (deadlock argument in its header) |

### Memory side (FINAL PLAN step 3)

| Module | Role | Made + lint | Unit test | In integrated sims | Mutants | Synth | Conf. | Notes / risks |
|---|---|---|---|---|---|---|---|---|
| `ddr_model` (M1) | simulated DDR channel | ✅ | ✅ latency, rate, fairness, strobes | ✅ | 3 ✅ | ➖ sim only | H | no refresh gaps; real DDR4 will be lumpier |
| `weight_streamer` (M2) | endless weight stream per channel | ✅ | ✅ rate, wrap, slow consumer | ✅ | 1 ✅ | ⬜ | H | reset bug fixed 2026-12-03 (now gated by `ws_run`) |

### Output path and token loop (FINAL PLAN step 4)

| Module | Role | Made + lint | Unit test | In integrated sims | Mutants | Synth | Conf. | Notes / risks |
|---|---|---|---|---|---|---|---|---|
| `row_dot` | int4 / int8 row GEMV | ✅ | ✅ (via O2) | ✅ | ➖ | ⬜ | H | |
| `stream_topk` (O1) | top-64 list | ✅ | ✅ K = 64 and 1 | ✅ | 1 ✅ | ⬜ | H | |
| `v4_lmhead` (O2) | int4 pass → top-K → int8 rescore → id | ✅ (NV 1,024 and 151,936) | ✅ synthetic ties + real rows | ✅ NV = 1,024 | 2 ✅ | ⬜ | H (logic) / L (full-vocab speed) | full vocabulary on one channel ≈ 11 ms/token: the 4-channel split + top-K merge is **not built** |
| `embed_fetch` (O3) | embedding-row fetch | ✅ | ✅ mock DDR | ✅ | 2 ✅ | ⬜ | H | |
| `token_loop` (O4) | the token sequencer | ✅ | ✅ mock engines, NL 4 / 28 | ✅ | 2 ✅ | ⬜ | H | |
| `token_ctrl` | O3 + O4 | ✅ | ✅ | ✅ | ➖ | ⬜ | H | |
| `rope_fetch` (O5) | cos/sin row per position from DDR | ✅ | ⬜ | ✅ | 1 ✅ | ⬜ | M-H | only tested end to end |
| `lm_pstream` (O5) | int4 lm_head stream with scale words | ✅ | ⬜ | ✅ | ⬜ | ⬜ | M-H | only tested end to end |
| `lm_rfetch` (O5) | int8 candidate rows | ✅ | ⬜ | ✅ | 1 ✅ | ⬜ | M-H | only tested end to end |
| `accel_core` (O5) | the whole accelerator (synthesizable) | ✅ (incl. NV = 151,936) | ➖ | ✅ O5 + B1 | via the above | ⬜ | M-H | `wr_quiet` / `ws_run` hooks added 2026-12-03 |
| `accel_sim` | accel_core + 4 ddr_models | ✅ | ➖ | ✅ O5 | ➖ | ➖ sim only | H | |

### Board layer (P6)

| Module | Role | Made + lint | Tested | Mutants | Synth / packaged | Conf. | Notes / risks |
|---|---|---|---|---|---|---|---|
| `axi_bridge` (B1) | core ports ↔ AXI4 master per bank | ✅ NR 3 / 4 | ✅ in B1 (random stalls, interleaved R, 4 KB checks) | 1 ✅ | ⬜ | M | no standalone AXI protocol checker (e.g. Xilinx AXI VIP) yet |
| `ctrl_regs` (B1) | AXI4-Lite, ap_ctrl_hs, interrupt | ✅ | ✅ start, done clear-on-read, idle, ISR, read-back | ⬜ | ⬜ | M | must match what XRT expects; partial byte strobes untested |
| `accel_axi` (B1) | kernel: core + bridges + io unit | ✅ | ✅ two runs (param load, eos stop, KV overwrite) | 1 ✅ | ⬜ | M | flush between runs added 2026-12-03 |
| `axi_mem_model` | AXI4 slave bank model | ✅ | ✅ (used by B1) | ➖ | ➖ sim only | H | random ready, interleave, delayed write visibility |
| `kernel_sim` | accel_axi + 4 AXI banks | ✅ | ✅ B1 | ➖ | ➖ sim only | H | |
| `board/u250/accel_u250.sv` | Vitis top (generated) | ✅ lint | ⬜ | ➖ | ⬜ | L | never packaged |
| `board/u250/kernel.xml`, `package_xo.tcl` | Vitis packaging | ✅ written | ⬜ | ➖ | ⬜ | L | needs Vivado; arg offsets mirror `ctrl_regs` |
| `board/u250/connectivity.cfg` | DDR / SLR mapping | 🟡 draft | ⬜ | ➖ | ⬜ | L | per-slice pblocks still needed (B2) |
| host program (B3) | XRT host code | ⬜ | ⬜ | ➖ | ⬜ | ➖ | not started |

---

## 2. Integration results (the tests that join everything)

| Test (`hw/tb/…`) | What it proves | Result | Key numbers |
|---|---|---|---|
| `decoder_layer` (L7) `layers_from_empty_cache` | one real layer pair, the engine building its own KV cache; h after every layer + final norm | ✅ bit-exact | 27.0k cycles per layer at 1 word/cycle |
| `decoder_layer` `cache_block_boundary` | reads that cross the first 16-token KV block and its scale word | ✅ bit-exact | positions 16, 17 |
| `decoder_layer` `perf` (M3, `BW=755`) | layer time at the U250's DDR rate | ✅ (and bit-exact) | **33.4k cycles vs 31.7k floor; DDR busy 94.7–95.4%**; trace at position 63 (2026-12-14): 34.2k vs 32.4k (weights + KV), 94.6% busy, idle only in 4 FIFO-full dips |
| `accel` (O5) | the whole chip: prompt → ids, reduced model | ✅ ids + every lm_head input bit-exact | 72.9k cycles per generated token (2 layers + 1,024 rows) |
| `kernel` (B1) | the host's view through AXI4-Lite + 4 AXI4 masters | ✅ run 1 [74, 359]; run 2 [845, 845, 551] (eos stop) | 257k and 274k cycles; R beats per bank 384k–466k; deepest AXI read queue 9 |

Projection (not a measurement): 28 layers × 33.4k cycles ≈ 0.94 M cycles ≈ **3.1 ms per token for the layers of
Qwen3-1.7B at 300 MHz** (short context). The lm_head comes on top, and its fast version is the open item above.

## 3. Golden models and data (`hw/golden/`, Python)

| File | Role | Status | Conf. |
|---|---|---|---|
| `lowrank_golden.py` (G3) | linear, stages a–e | ✅ checked by `test_golden.py` | H |
| `packer.py` (G4) | weight records, D = 6 | ✅ round trips on all real layers | H |
| `vectors.py` (G5) | random + real test vectors | ✅ | H |
| `lmhead_golden.py` (G7) | V4 lm_head | ✅ 99.0% top-1 vs fp32 | H |
| `attn_golden.py` (G8) | attention, int8 + FWHT KV | ✅ checked by `test_golden.py` | H |
| `layer_golden.py` (G6) | one decoder layer as the RTL computes it | ✅ vs float64: F16 1.3% median | H (as a model of the RTL) / M (as a model of accuracy) |
| `images.py` | DDR images (weights, KV, params) | ✅ (used by L7 / O5 / B1) | H |
| `accel_golden.py` | reduced end-to-end model (O5 / B1) | ✅ | H |
| `export_*.py`, `format_sweep.py`, `v4_sweep.py` | data export, design studies | ✅ | ➖ |
| `test_golden.py` | independent checks of the golden models | ✅ 13 tests | H |
| perplexity through the bit-exact chain | model-level accuracy of the RTL formats | ⬜ | ➖ |

## 4. Regression

| Item | State |
|---|---|
| `tb/run_all.sh`: 44 lint configurations + 34 test configurations | every entry has passed on its own; **a single full run after today's changes is still to do** |
| `tb/mutants.sh`: 40 mutants | **40 / 40 caught** (`l4kv_block` first hung its test → loops bounded → caught on re-run; the O5 / B1 mutants caught on their first run) |
| Second simulator / X-propagation | ⬜ only Verilator (2-state); planned: an `--x-initial unique` run |
| Reset in the middle of a run | ⬜ |
| Synthesis / timing / area (DoD 5) | ⬜ needs Vivado |

## 5. Bugs and test gaps found (so the next reader knows the checks are real)

| Date | Where | Bug | Found by |
|---|---|---|---|
| 2026-11-29 | `sign_addtree` test | a z-FIFO credit off-by-one mutant survived: the back-pressure test never filled the FIFO | mutant run → new throttle test |
| 2026-11-29 | `attn_head` | `cond ? '0 : (a >>> s)` made the shift logical | bit-exact test |
| 2026-11-29 | `token_loop` test | the output reader was always fast, so the hold path never ran | mutant run → `slow_output_reader` test |
| 2026-12-03 | `in_quant` | group-multiple assertion fired for GROUP = 0 | L7 integration |
| 2026-12-03 | `rmsnorm` | sum of squares shifted as a whole (precedence) | bit-exact test (mutant keeps it covered) |
| 2026-12-03 | `accel_core` / board | **weight streamers ran from reset**, before images and bank addresses were valid → misaligned weight stream on the board | B1 kernel test |
| 2026-12-03 | `accel_core` / board | no read-after-write ordering across AXI IDs → layer done now waits for B responses (`wr_quiet`) | design review while writing B1 |
| 2026-12-03 | `kv_cache` test | no cycle limits: a bad mutant hung the run | mutant run |

## 6. Open items, ranked by my sense of risk × importance

1. ⬜ **Vivado synthesis + timing** for U1–U4, then the full kernel, with per-slice pblocks (S1, B2). Everything
   about speed depends on it.
2. ⬜ **4-channel lm_head** (rows split over the banks, 4 top-K lists merged): from ≈11 ms to ≈2.7 ms per token.
3. ⬜ **Perplexity** of the full 28-layer model through `layer_golden` (golden chain, no RTL needed): settles F16 vs
   F8X and int8 KV at model level.
4. ⬜ **X-initialization run** (`--x-initial unique`, several seeds) of L7 / O5 / B1.
5. ⬜ **Long-context test**: kv_cache at PMAX boundaries; L7 at position ≥ 64 with a preloaded cache.
6. ⬜ **Full `run_all.sh`** in one go (≈35–45 min).
7. ⬜ Unit tests for `buf_reader`, `rope_fetch`, `lm_pstream`, `lm_rfetch` (cheap; today they are covered only end to end).
8. ⬜ Host program (B3), board bring-up (B4), board questions (B5), GPU baseline (S2).

## How to update

- When a test, mutant or synthesis result comes in, change the matching row and the date at the top.
- Keep "Conf." honest: raise it only after evidence (a new test, a mutant, synthesis), and lower it when a bug turns
  up nearby.
- Dated narrative goes to `PROGRESS.md` (Log); measured numbers for the final report go to `final_report_tracker.md`.
