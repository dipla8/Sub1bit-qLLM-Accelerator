# HDL plan and progress

The working tracker for the SystemVerilog accelerator. Update it whenever a step changes state, and add a dated line to the **Log** at the bottom.
Measured results that belong in the final report also go into `../final_report_tracker.md`.

**Next action:** the optimization modules of FINAL PLAN steps 2 and 4 are built and verified in simulation (O1 top-K, O2 V4 lm_head, L4 attention core, O3 embedding fetch, O4 token loop). Next: L3 (FWHT + int8 KV quantizer; per-token K/V scales are the attn_head input format), then M1 `ddr_model` / M2 `weight_streamer`, L1 `rmsnorm`, L2 `rope`, L5, then L7 (one full layer). Run everything with `hw/tb/run_all.sh`; `hw/tb/mutants.sh` must report every mutant CAUGHT (see Conventions).

Status: `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked (reason in the line)

---

## Goal

Build a board-independent SystemVerilog core for sub-1-bit LLM decode, following `../FINAL PLAN.txt` steps 2–4:
- Every unit matches a Python golden model bit-for-bit.
- Performance claims are checked in simulation against a DDR model limited to the real bandwidth. This covers no barrier between the two GEMVs, FIFO sizing, the fixed read order, and DDR idle %.
- A thin `board/u250/` layer is the part to adapt once board access exists.

Out of scope, so don't plan or propose them: the residual branch and LUT-GEMV.

## Locked decisions

| Topic | Decision |
|---|---|
| Toolchain | WSL2 (Ubuntu 24.04) + Verilator (apt, 5.020) + cocotb 1.9.2 (Python testbenches) + GTKWave. Vivado comes later, only for synthesis numbers and the board build. |
| Why cocotb 1.9.2 | cocotb 2.x needs Verilator ≥ 5.036. To upgrade, build Verilator from source and update the Makefiles (`TOPLEVEL`/`MODULE` → `COCOTB_TOPLEVEL`/`COCOTB_TEST_MODULES`). |
| Test vectors | Real weights from the Qwen3-1.7B NanoQuant checkpoints (`C:\Users\konst\nq_runs`, plain-1.0 / plain-0.55). Qwen3-4B is the main target later. |
| Activation formats | **Agreed 2026-11-29:** the two implementations are **int8 lanes** (with an optional shared exponent per 32 inputs, MX-style) **vs int16 lanes** (per-vector scale). bf16 appears only at the inputs/outputs of a linear (converted once per vector). Reason: the G3 preview showed int16 is ~20× more accurate than GPU bf16, so floating-point adders aren't needed. **Refined by G2 (2026-11-29):** every scale is a power of two (conversions are shifts). The int8 implementation is **F8X** (exponent per 32, range-capped DZ = 8); the exponent is required, not optional, because int8 with one exponent per vector (F8) reaches 27% error on outlier tokens. The int16 implementation is **F16**. Spec: `golden/FORMATS.md`. |
| Board | Alveo U250: 4 SLRs, 1 DDR4 channel each, ~14.5 GB/s measured per channel by the user. The design uses one slice per channel, split along the rank dimension. |

## Conventions (all RTL in `rtl/`)

- **Clock / reset:** one clock `clk`, target 300 MHz. Synchronous active-low `rst_n`, which matches Vitis `ap_rst_n`.
- **Streams:** AXI-Stream style valid/ready, `s_*` = input (sink), `m_*` = output (source). A transfer happens when valid && ready. Outputs are registered, with no combinational path from ready to valid.
- **Data word:** 512 bits (U250 DDR AXI width). `LANES = 512` per slice. Bit i of a word is element i (LSB = lowest index).
- **Sign bit:** 1 means −1 and 0 means +1, the same as the float sign bit, so applying a sign is a conditional negate. The packer converts from NanoQuant's convention.
- **Weight record** for rank index k: the V row (IN bits), then the U column (OUT bits). For every Qwen3 shape, IN + OUT is a multiple of 512, so there's no padding. V rows run `D` records ahead of U columns, so z_k is ready when u_k arrives. `D` is fixed in G4.
- **Portability:** only the synthesizable subset that both Verilator and Vivado accept. No vendor primitives or IP in `rtl/`: memories and DSPs are inferred. Vendor-specific code lives in `board/`.
- **Parameters:** `LANES`, `XW` (activation lane width), `ACCW` (accumulator width), `IN`, `OUT`, `R`, `D`. Every unit documents its latency in cycles in its header comment.
- **Running (WSL):** `bash /mnt/c/Users/konst/OneDrive/Desktop/extreme_quant/hw/tb/run_all.sh` lints every unit in every configuration and runs every cocotb test, printing one PASS/FAIL line each (logs in `~/hwbuild/logs/`). Add each new unit there. From Windows: `MSYS_NO_PATHCONV=1 wsl -d Ubuntu-24.04 -u root -- bash <script>` from Git Bash. Don't put `$vars` in inline `wsl ... bash -c` commands, because `wsl.exe` expands them first.
- **Verification layers:** (1) `golden/test_golden.py` checks the golden model itself against exact `Fraction` arithmetic and the float32→bf16 bit trick (run by `run_all.sh`); (2) cocotb unit tests, each with a sim-time timeout so a deadlock fails instead of hanging; (3) `tb/mutants.sh` plants 20 lint-clean bugs (U1, U2, FIFO, O1–O4, L4) and requires every one to be caught. Add mutants for each new unit. Files written from Python on Windows must use `newline="\n"`, because CRLF breaks the bash scripts.
- **Verilator 5.020 quirks:** (1) no non-blocking assignments to unpacked-array elements inside `for` loops longer than 64 iterations, so use `for (genvar ...)` with one always block per element; (2) VPI values are capped at 2048 bits unless built with `-CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048`, which every tb Makefile sets.
- **Naming:** "skip-add" means the transformer's skip connection (x + f(x)). Don't call it "residual"; that word is reserved for the dropped LittleBit branch.

## Definition of done (per RTL unit)

1. `verilator --lint-only -Wall` is clean.
2. A cocotb test matches the golden model bit-for-bit on random vectors and on real-checkpoint vectors.
3. A throughput test passes: 1 word/cycle with continuous valid, and correct results under random back-pressure / valid gaps.
4. Latency and II (cycles between accepted inputs) are documented and checked by the test.
5. (Once Vivado exists) out-of-context synthesis on xcu250 records LUT / FF / DSP / BRAM / Fmax in the unit table below and in tracker C1.

## Layout

```
hw/golden/      Python (numpy) bit-exact model, record packer, vector generator
hw/rtl/         SystemVerilog units (board-independent)
hw/tb/<unit>/   cocotb test + Makefile per unit (build output goes to ~/hwbuild in WSL)
hw/syn/         Vivado out-of-context synthesis scripts and results
hw/board/u250/  Vitis RTL-kernel top (accel_u250.sv, generated by gen_wrapper.py), kernel.xml, package_xo.tcl,
                connectivity.cfg (draft); host skeleton todo (B3)
hw/setup/       toolchain setup (setup_wsl.sh)
```

---

## P0: Toolchain and repo

- [x] **T0.1** WSL2 installed. The platform was enabled by the user before the reboot; the distro was installed afterwards with `wsl --install -d Ubuntu-24.04 --no-launch`. No Linux user has been created yet, so the default user is **root**. Opening "Ubuntu" from the Start menu still offers first-run user creation; after that, re-run T0.2 as that user (apt is already done, so it only builds the venv).
- [x] **T0.2** `setup_wsl.sh` run as root: Verilator 5.020, cocotb 1.9.2, numpy and pytest in `/root/venvs/hw`; builds go to `/root/hwbuild`.
- [x] **T0.3** Smoke test passes.
- [x] **T0.4** `nvidia-smi` in WSL: RTX 4070, driver 610.88, 200 W power limit.
- [ ] **T0.5** Version control: `git init` for the repo? (Waiting for the user's OK.)

## P1: Golden model (Python / numpy, bit-exact). This is the reference for everything else.

- [x] **G1** Exporter (Windows venv with torch, `TORCHDYNAMO_DISABLE=1`): dump one or more linears from a 1.7B checkpoint (sign matrices, s_pre, s_post, and the latent scale if present; NanoQuant default has none, so it's ×1), plus real input activations captured at that layer. Output: `.npz`. Pick shapes: one attention linear and one MLP linear, plus block-3 down_proj (the outlier case).
- [x] **G2** Number-format spec `golden/FORMATS.md`. All scales are powers of two; the only roundings are at stage a and stage e (RNE); z is kept exact (no requantization, no barrier). Formats: F16, F8X (g32, DZ 8), and F8 (rejected). Worst-case widths are fixed for both models: `ZW = 30`, per-slice `ACCW = 40`, cross-slice sum 42.
- [x] **G3** `golden/lowrank_golden.py`: integer-exact stages a–e (numpy only, imported by the tests). Results in `golden_eval.json` (see Log).
- [x] **G4** `golden/packer.py`: record stream with `D = 6` (D = 4 stalled the U4 stream 3 cycles per k/v linear, see Log), zero padding asserted, unpacker, round trips on random shapes and on all 5 real layers × 4 slices. Also holds the cocotb packing helpers.
- [x] **G5** `golden/vectors.py`: random cases (bf16 with injected outliers and zeros) and real cases (token 0 = attention sink, the worst token for the format, random tokens), generated on the fly. No vector files.
- [x] **G6** `golden/layer_golden.py` (data: `export_layer.py` → `hw_data/layer_L{0,1,3}.npz` + `model_global.npz`): one decoder layer exactly as the RTL computes it (rmsnorm, q/k/v, q_norm/k_norm, RoPE, FWHT, int8 KV with an 8-bit-significand bf16 scale, attention, inverse FWHT, o, skip-add, gate/up, SiLU·mul, down; every rule in its header). Error of the layer's own contribution vs float64 math of the same quantized weights, 128 tokens, median/max: **F16 1.25–1.30% / 3.3–7.7%**, F8X 1.6–2.9% / 3.6–10.3%, the GPU's bf16 layer 0.56–0.83% / 1.1–2.8% (`layer_eval.json`; the int8 KV cache is part of ours, see G8). Its RoPE table matches the model's cos/sin in all entries. `golden/images.py` packs the DDR images (weight blobs per slice, KV regions, parameter words); `golden/accel_golden.py` is the reduced end-to-end model of O5.
- [x] **G7** `golden/lmhead_golden.py` (data: `export_lmhead.py`, `lm_head_in.npz` + the 622 MB weight in `C:\Users\konst\nq_runs\hw_data`): V4 = int4 first pass (8-bit row scale, Ea = −12) → top-K (K = 64) → exact int8 rescore (bf16 row scale) → exact argmax, ties to the lower index. E7 (`v4_sweep.py`): a 1-bit sign first pass has recall@64 of only 22%, int2 95%, int4 100%, so the first pass is int4.
- [x] **G8** `golden/attn_golden.py` (data: `export_attn.py` → `hw_data/attn_L{1,3,20}.npz`, real q/k/v/o after RoPE): one-pass base-2 softmax attention for one KV head (2 query heads). q in F16 lanes (s_pre = 1); logit T = RNE(q·k · Mk · CM · 2^(…)) with the integer constant CM = round(log2(e)/√128 · 2^19) = 66856, F = 10 fraction bits, clamped to 32 bits; weight 2^(T/1024) = table E2[f] (1024 × 17 bits) shifted by the integer part; running maxima for l and acc; final reciprocal R = ⌊2^48/l_norm⌋ (18-bit restoring division) and RNE to bf16. `evaluate()` → `attn_eval.json`. Checked by `test_golden.py` (decimal table, exact rational bounds, float64 accuracy).

## P2: Datapath units (one slice). Steps a–e of FINAL PLAN step 2.

| ID | Unit | FINAL PLAN stage | Status | Lat / II | LUT | DSP | Fmax |
|---|---|---|---|---|---|---|---|
| U1 | `sign_addtree` (+ `addtree_pipe`, `sync_fifo`): LANES-wide ±x adder tree, per-group shift (F8X), word accumulator, z FIFO | b | [~] DoD 1–4 ✓, synth todo | 12 / 1 | | | |
| U2 | ~~`sign_accum`~~: removed 2026-12-30, U is read by rows on U1 (see Log) | d | gone | | | | |
| U3a | `in_quant`: x·s_pre (8×8 significands), exponent pass, XW lanes + group shifts | a | [~] DoD 1–4 ✓, synth todo | 12 / vector period 2·IN/PL + 6 | | | |
| U3e | `out_conv`: y × s_post significand, leading-zero count, RNE to bf16 | e | [~] DoD 1–4 ✓, synth todo | 7 / LANES/OL beats + 1 per word | | | |
| U4 | `lowrank_linear` (+ `lowrank_slice`): fused rank-1 streaming engine (U1 + U2 + U3, record parser, D = 6 lookahead, ping-pong x buffer) | a–e fused | [~] DoD 1–4 ✓, synth todo | weights 1 word/cycle, 0 stall inside a linear, 0 gap between linears | | | |

The format is chosen by parameters: F16 = `XW 16, GROUP 512, DZ 0`; F8X = `XW 8, GROUP 32, DZ 8, SHW 4`. U2 has the same widths in both formats (FORMATS.md §5). Stage c (s_mid) doesn't exist in NanoQuant's default, so there is no unit for it.
Tests per unit: full rate (bit-exact, II = 1 and the exact latency asserted), random valid gaps + slow consumer, worst-case width corners, and real checkpoint vectors (sink token + worst token). U2 also covers back-to-back linears and a per-slice rank range.

## P3: Memory side (FINAL PLAN step 3)

- [x] **M1** `ddr_model` (sim only): NR read ports (request = word address + length) + 1 byte-strobed write port, 512-bit words, bandwidth BWN/BWD words/cycle (0.755 = 14.5 GB/s at 300 MHz), first word LAT + 2 cycles after the request, writes before reads, round-robin between read ports; image loaded at run time (`ld` → `$readmemh` of `$IMGDIR/ddr<ID>.hex`, the plusarg set by the Makefiles). No refresh gaps modelled. Tests (`tb/ddr_model`): latency, rate (±0.003), fair share between ports (0.95–1.05), strobes.
- [x] **M2** `weight_streamer`: each channel's weight blob as an endless loop over the NL layers in 64-word bursts into a 256-word FIFO (requests only for free FIFO space). Tested at the DDR rate (±0.005) and with a slow consumer. Since 2026-12-27 every `OCN`-th word (7 on the board, 0 = off) comes from UltraRAM instead of DDR, see the log.
- [x] **M3** One full layer on 4 slices against 4 `ddr_model`s (`tb/decoder_layer` test `perf`, `make BW=755 TESTCASE=perf` → `l7_perf_bw<BW>.json`). At **0.755 words/cycle: 33.4k cycles per layer vs a 31.7k-cycle weight floor; DDR busy 94.7–95.4%**; 1.4–1.7k idle cycles per layer (weight FIFO full during attention and norms). At 1.0 words/cycle: 27.0k vs 23.9k. FIFO-depth / D sweep not done (D = 6 already gives 0 stalls inside a linear, U4). Trace (`make BW=755 TESTCASE=trace`, skipped in the regression → `l7_trace_bw755.json`): layer 0 at position 63 (62-token cache preloaded, still bit-exact) = **34,176 cycles vs a 32.4k floor (weights + 522 KV words), DDR busy 94.6%, 1,765 idle cycles, 0 starved**; the channel idles only in 4 dips where the weight FIFO is full (RMSNorm at layer start, attention, add + RMSNorm, SiLU × up), and each KV head's 256-word read takes turns with the weight stream (round robin).

## P4: Layer-level units (FINAL PLAN steps 2 and 4)

- [~] **L1** `rmsnorm` (N = 2048 for the layer norms and the final norm, N = 128 for q_norm / k_norm): bit-exact vs G6. Synth todo.
- [~] **L2** `rope`: bit-exact vs G6; the cos/sin row comes from a DDR table (`rope_fetch`, O5). Synth todo.
- [~] **L3** `fwht` + **int8** KV quantizer (per-token bf16 scale with an 8-bit significand; a power-of-two scale was measured worse, layer 3 max error 11% → 17%), also the inverse FWHT of the attention output: bit-exact vs G6. int4 K is unusable (G8 log entry). Option: K mean-smoothing halves the int8 error on layer 1. Synth todo.
- [~] **L4** `attn_head` (core): one KV head, G = 2 query heads, KV streamed at 1 word/cycle (K words then V words per token), q·k → base-2 logit → 2^x table → online softmax → ·v → reciprocal → bf16. Bit-exact vs G8 for KW = VW = 8 and KW = VW = 4 (5 tests each, incl. real Qwen3 layers 3/20 at T = 1 … 512). Latency 54 cycles (55 for int4 K) from the last KV word to the first output beat; output 8 beats. **`kv_cache`** (KV addressing): one per DDR channel (2 KV heads each); region per (layer, head), blocks of 16 tokens = 65 words ([scale word with the 16 tokens' K/V scales][K0 K1 V0 V1] × 16), one burst per head per layer for tokens < pos, the current token from on-chip; tests from an empty cache (positions 0–40) and from a preloaded image across the block boundary. The 8-head wrapper is part of L7 (4 channels × 2 KV heads). Synth todo.
- [~] **L5** `ew_bf16` (OP 0 = skip-add, OP 1 = SiLU(gate) ⊙ up with the 1025-entry σ table): bit-exact vs G6. Synth todo.
- [~] **L6** `slice_reduce`: sums the 4 slices' partial y (42 bits) beat by beat and feeds one `out_conv`. Synth todo.
- [~] **L7** `decoder_layer`: one full Qwen3 layer on 4 slices (`lowrank_slice` × 4 + L6 + out_conv, L1, L2, L3, L4 × 4 channels with `kv_cache`, L5 × 2, on-chip buffers read through `buf_reader`), commands LAYER / FINAL / DUMP, parameter memories (s_pre, s_post, norm weights) loaded once through `pw_*`. **Bit-exact vs G6 on real layers 0 and 1** with real weight records streamed from 4 `ddr_model`s: positions 0–2 from an empty cache (h after every layer + the final norm) and positions 16–17 from a preloaded 16-token cache. Performance: M3. Synth todo.

## P5: Output and token loop

- [~] **O1** `stream_topk`: sorted register list, K = 64, II 1, latency 1, read-out K beats best first; order (score desc, index asc); merges 4 slices (the slices' top-K lists streamed back in). Tests K = 64 and K = 1. Synth todo.
- [~] **O2** `v4_lmhead` (+ `row_dot`, int4/int8 GEMV row engine, latency 3 + log2(WL)): in_quant → int4 first pass at 1 word/cycle (no stall asserted) → O1 → candidate indices out (c_*) → int8 rescore rows in (r_*) → exact aligned compare → token id. Bit-exact vs G7 on synthetic rows with planted ties and on real lm_head rows (tokens 0, 100, 401). Synth todo.
- [~] **O3** `embed_fetch`: id → one DDR read request (64 words of the bf16 row), 2-row FIFO with in-flight credit (rd_ready always 1). Prompt rows are prefetched (wait 1 cycle); a decode row costs one DDR round trip, since its id only exists after the lm_head.
- [~] **O4** `token_loop` (+ `token_ctrl` = O3 + O4): start(plen, max_new, eos) → per position: layers 0 … NL−1 → lm_head only for the last prompt token and generated tokens → id out (o_last) and fed back; stops at EOS / max_new / PMAX. Overhead: 1 cycle per engine hand-over (asserted, any engine timing). Tested with mock DDR / layer / lm_head engines at NL = 4 and 28.
- [~] **O5** `accel_core` (token_ctrl + decoder_layer + v4_lmhead + `rope_fetch` + `lm_pstream` (int4 rows in groups of 64 with one scale word) + `lm_rfetch` (33-word int8 rows) + 4 weight_streamers on 4 DDR channels × 3 read ports) and `accel_sim` (+ 4 `ddr_model`s). Reduced model (`golden/accel_golden.py`): real layers 0 and 1, the final norm, a 1,024-token vocabulary (the prompt's ids + the lowest others), tied embedding (bf16 lm_head rows; checked on all 128 exported layer-0 inputs), V4 lm_head. Test `tb/accel`: prompt ids in, **generated ids bit-exact** (3 of 3), and the lm_head input of every generated token bit-exact (2048 lanes). 72.9k cycles per generated token at 1 word/cycle (2 layers + 1,024 rows). The full vocabulary lints (NV = 151,936) but is untested and would be slow on one channel (156 MB of int4 rows ≈ 11 ms/token at 14.5 GB/s); splitting the rows over the 4 channels with a merge of 4 top-K lists is not built. **Update 2026-12-27: built** (`lm_head`, `rd_share`), full size simulated at 808,768 cycles per token.

## P6: Board layer skeleton (U250). The part to adapt once there's access.

- [~] **B1** `accel_axi` (+ `ctrl_regs`: AXI4-Lite, ap_ctrl_hs, GIE/IER/ISR, scalar args plen / max_new / eos / flags, 64-bit buffer addresses bank0–3 and io; `axi_bridge` × 4: the core's word-address ports onto one AXI4 master per bank, bursts ≤ 64 beats that never cross 4 KB, ARID per port, credit-reserved return FIFOs so RREADY is always 1, single-beat writes with B counting) and the Vitis top `board/u250/accel_u250.sv` (lint only). io buffer: parameter image, prompt ids, count + generated ids. Sim: `kernel_sim` = accel_axi + 4 `axi_mem_model`s (random AR/AW/W ready stalls, R beats of different IDs interleaved at random, writes visible only 30 cycles later with their B, protocol checks). `kernel.xml` and `package_xo.tcl` are untested (no Vivado). See the 2026-12-03 log for the test result.
- [ ] **B2** Connectivity config: `sp=` DDR[0..3] drafted in `connectivity.cfg`; per-slice SLR placement needs pblocks (todo)
- [ ] **B3** Host skeleton (XRT C++ or pyxrt): load weights to the banks, start, read tokens, log power
- [ ] **B4** First on-board job: DDR bandwidth microbenchmark (all 4 banks at once). Fill in the real GB/s.
- [ ] **B5** Questions for the board owner: access method, Vitis/XRT version, platform name (e.g. `xilinx_u250_gen3x16_xdma_*`), Linux build machine

## P7: Measurements → `final_report_tracker.md`

- [ ] **S1** Vivado out-of-context synthesis of U1–U4, int8 vs bf16-fixed (and MX if kept), on xcu250 → C1. Needs Vivado installed.
- [ ] **S2** GPU baseline in WSL: NanoQuant CUDA kernels, batch-1 decode tok/s + NVML power, same model and formats → C3
- [ ] **S3** Board runs: tok/s, board power, tok/J, % of bandwidth reached → C2 / C3

---

## Open questions / blockers

- Vivado not installed; needed only for S1 and the board build.
- Board access details unknown (B5).

## Log

- 2026-11-29: Tracker created. Toolchain chosen (WSL2 + Verilator + cocotb). Residual branch and LUT-GEMV removed from scope. Setup script and smoke test written (`setup/setup_wsl.sh`, `tb/smoke/`); not run yet because WSL isn't installed.
- 2026-11-29: G1 done. `golden/export_linears.py` → `golden/data/qwen3-1.7b-nq-1.0/` (5 linears: L0 q/k/gate, L3 down, L27 down; 512 wikitext2 tokens; bf16 kept as raw bits). Facts: x and scales are bf16; no s_mid (stage c = ×1); PyTorch-bf16 vs fp32-math output error ≈ 0.28% (the GPU's own rounding floor); outliers: L3 down x absmax 33.5 vs rms 0.46, L27 down absmax 3344 vs rms 49.
- 2026-11-29: G3 preview (`golden/format_sweep.py` → `format_sweep.json`): single-linear output error vs fp32 math, 5 real layers. GPU bf16 floor 0.26–0.30%. int8 per-token 0.62–1.85% (worst token 16% on L3 down, the outlier layer). int8 + shared exponent/32 (MX) 0.36–0.50% (worst 2.3%). **int16 per-token 0.011–0.018%, the same as 24-bit fixed point and ~20× better than the GPU.** So the 'bf16 implementation' can use int16 lanes with a per-vector block exponent instead of 24-bit lanes. Requantizing z to int8 adds little on top of int8 inputs, but keep z wide anyway (adders are cheap). Candidate formats for G2: int8 per-token, int8+exp/32, int16 per-token. End-to-end PPL is still needed (G6).
- 2026-11-29: User agreed to int8 vs int16 lanes (bf16 only at I/O). User rebooting to finish the WSL2 install; work resumes at the "Next action" line.
- 2026-11-29 (after the reboot): WSL had the platform but no distro. Installed Ubuntu-24.04 with `--no-launch` and ran setup as root. Smoke test passes and the GPU is visible (P0 done except T0.5 git).
- 2026-11-29: G2–G5 done. Bit-exact error incl. the final bf16 rounding, 5 real layers: floor bf16(fp32) 0.17%; **F16 0.17% (= floor, better than the GPU's 0.26–0.30%)**; **F8X 0.40–0.52%, worst token 2.3%**; F8 0.86–2.6%, worst token 27%, so rejected. F8X sweep: DZ 6/8/12 identical, DZ 4 slightly worse; group 16 ≈ 20% better and group 64 ≈ 25% worse than 32. Widths after alignment are identical for F8X and F16 (z 30, y 40 per slice), so U2 is the same hardware in both.
- 2026-11-29: U1 `sign_addtree` and U2 `sign_accum` RTL written. `run_all.sh`: lint clean in 7 configurations; 16/16 cocotb tests pass (U1 F16/F8X, U2 NW 2/4). Measured: U1 latency 12, II 1; U2 latency 2, II 1, read-out 1 word/cycle. Worst-case corners use z 30/30 bits and y 39/40 bits, confirming the G2 widths. Real vectors (L3 down, L0 q, L0 k, incl. sink and worst tokens, full rank and one slice) are bit-exact. Two Verilator quirks fixed (see Conventions).
- 2026-11-29 (verification pass, user asked "did you test everything?"): Added `golden/test_golden.py` (5 independent checks, all pass; a planted ties-round-up bug fails all 5). Added test timeouts, U1 real vectors on all 5 layers, U2 simulated at NW 1/2/4/12/19 (real full-rank gate_proj at NW 12; NW 1/19 have no real layer, so random + corner only). Mutation run: 9/10 caught at first. **Missed: the z-FIFO credit off-by-one.** The U1 "back-pressure" test never actually filled the FIFO (the consumer was faster than the producer). Added `fifo_full_throttle`: full-rate input, 5% ready, asserts > 100 stall cycles (781 measured), all z bit-exact. Now 10/10 caught. Totals: 30 cocotb tests across 7 configurations, lint clean, 5 golden checks.
  Still unverified: timing and area (no Vivado, DoD 5); stage a/e RTL (U3) and the D = 4 stream in RTL (U4) don't exist yet; reset in the middle of a stream; only one simulator (Verilator). Real-vector runs use row subsets for U1 (16–48 rows of up to 1504).
- 2026-11-29: U3a `in_quant`, U3e `out_conv`, U4 `lowrank_linear` done (DoD 1–4): bit-exact vs G3 for F16/F8X × k_proj (full rank 640) and down_proj (one slice, 376 ranks), real vectors. **D = 4 was too small:** the k/v shapes (OUT 1024) stalled the weight stream 3 cycles per linear, so G4 is now D = 6, which gives 0 stall cycles. A ping-pong x buffer hides stage a of the next linear: 0 idle cycles between linears.
- 2026-11-29: Optimization modules (user: "build all modules of the optimizations"). **O1** `stream_topk` and **O2** `v4_lmhead` + `row_dot`: bit-exact vs G7. V4 picks the same token as fp32 math 99.0% of the time (512 real tokens), the same as a full int8 GEMV (99.0%) and better than the GPU's own bf16 (97.5%). It reads 148 MB of int4 + 64 × 2 KB per token instead of 622 MB of bf16. A 1-bit sign first pass fails (recall@64 22%).
- 2026-11-29: **KV-format finding (G8, real layers 1/3/20, relative L2 error of the attention output, median/max):** int4 K + int4 V with FWHT 26%/117% (L1), 27%/380% (L3), 12%/68% (L20), so **int4 K is unusable**; neither groups of 32 nor K mean-smoothing rescues it. int8 K + int8 V with FWHT: 1.8%/4.9%, 1.6%/11%, 0.7%/2.2%. Without the FWHT, int8 gives 9%/29% (L1). K mean-smoothing brings int8 on L1 to 0.7%/2.1% (an L3 option). int4 V alone costs ~10%. The fixed-point softmax itself adds 0.17–0.19% median (max 0.46%), the same as the GPU's bf16 attention (0.17%). A bf16 constant for log2(e)/√128 (0x3E03, 0.3% off) doubled that error, hence the integer CM.
- 2026-11-29: **L4** `attn_head` bit-exact for KW = VW = 8 and 4. Bug found on the way: `cond ? '0 : (a >>> s)` made the shift logical (an unsized `'0` in a `?:` makes the expression unsigned), which corrupted negative accumulators; fixed by computing the shift in its own statement (mutant `l4_shift_logical` keeps it caught). **O3** `embed_fetch` + **O4** `token_loop` (`token_ctrl`): mock-engine tests pass at NL 4/28 (prefetch, EOS / max_new stops, slow reader, 1 cycle per hand-over). `test_golden.py`: +3 attention checks (8 total). `run_all.sh` now lints 21 configurations and runs 19 test configurations (all pass); `mutants.sh` has 20 mutants. Mutation run: 19/20 caught at first. **Missed: `o4_overwrite`** (the next id overwrites one the host hasn't read). The test's output reader was always faster than the token rate, so the hold path never ran. Added `slow_output_reader` (0.2% ready; the lm_head result was held 1,711 cycles), and now 20/20 are caught.
  Still unverified: synthesis (no Vivado), the units joined into a layer (L7), KV-cache and weight streaming against a DDR model (M1–M3), reset in the middle of a stream.
- 2026-12-03: **The whole RTL is built and simulated end to end** (user: "make module required for the entire rtl implementation and make sure it works"). Status board: `hw/STATUS.md`. New: G6 `layer_golden` + `export_layer`, L1 `rmsnorm`, L2 `rope`, L3 `fwht`, L5 `ew_bf16`, L6 `slice_reduce`, L4 `kv_cache`, `buf_reader`, L7 `decoder_layer`, M1 `ddr_model`, M2 `weight_streamer`, O5 `rope_fetch` / `lm_pstream` / `lm_rfetch` / `accel_core` / `accel_sim`, B1 `axi_bridge` / `ctrl_regs` / `accel_axi` / `axi_mem_model` / `kernel_sim` + `board/u250` (Vitis top, kernel.xml, package_xo.tcl, connectivity.cfg). Results:
  - L7 bit-exact vs G6 on real layers 0–1 (positions 0–2 from an empty cache incl. the final norm; positions 16–17 across the first KV block). One layer = 27.0k cycles at 1 word/cycle, **33.4k at 0.755 words/cycle (DDR busy 95%, M3)**.
  - O5 reduced model (2 real layers, 1,024-token vocabulary, V4 lm_head): **generated ids and every lm_head input bit-exact**; 72.9k cycles per generated token at 1 word/cycle.
  - B1 kernel_sim, host's view (registers, interrupt, io buffer) on AXI memory models with random ready stalls, interleaved R beats and delayed write visibility: run 1 (parameters loaded, 3-token prompt) ids bit-exact in 257k cycles; run 2 (parameters kept, 2-token prompt, eos after 3 ids, KV cache overwritten) [845, 845, 551] bit-exact in 274k cycles; AXI R beats per bank 384k–466k, deepest read queue 9.
  - Bugs found by the new tests: (1) **weight streamers ran from reset**, before the images and the bank addresses were valid: on the board they would prefetch from address 0 and misalign the weight stream (O5 passed only because `ld` came one cycle after reset); now `ws_run` holds them in reset until a run starts and the kernel flushes the bridges' weight bursts first (K_FLUSH). (2) AXI gives no read-after-write ordering across IDs, so a layer now counts as done only when its KV writes have their B responses (`wr_quiet`). (3) `in_quant`'s s_nb group-multiple assertion fired for GROUP = 0. (4) kv_cache test loops had no cycle limit (the `l4kv_block` mutant hung it). (5) mutant `u2_end_early` still referenced the removed WLAST.
  - Timing facts: ddr_model first word LAT + 2 cycles after the request; KV block = 65 words (1.6% overhead); the int4 lm_head stream carries one scale word per 64 rows (0.1%).
  - Regression: `run_all.sh` has 44 lint and 34 test configurations; `mutants.sh` has 40 mutants, **all 40 caught** (see `STATUS.md`).
  Still unverified: synthesis / timing / area (no Vivado; DoD 5 for every unit), the Vitis packaging and placement, the full-vocabulary lm_head (split over 4 channels not built), perplexity of the full 28-layer model through the golden chain, reset in the middle of a run, a second simulator.
- 2026-12-14: M3 trace test (`tb/decoder_layer` `trace`, manual; `dl_tb` got trace outputs `wtake` / `wfill`): samples the 4 channels every 64 cycles through one token at position 63. Bit-exact (positions 62 and 63, both layers). Numbers in the M3 line. Used for `presentation/inference_pipeline.pptx` slides 10–12 (`presentation/pipeline_deck/m3_trace.py`).
- 2026-12-27: **lm_head over 4 channels, and every 7th weight word on chip** (user: "implement only 1 and 4" of `reports/cycles_per_token.html`; the weight FIFO stays at 256 words and the lm_head rows stay int4). Per token, short context: 4.17M → **1.63M cycles** (13.9 → 5.4 ms at 300 MHz).
  - **lm_head:** vocabulary row r lives on channel r % 4, both the int4 and the int8 copy. Each channel scans its 37,984 rows, keeps its best 64 and rescores them; `exact_max` picks the best of the 4 winners (ties → lower id). So 256 rows are rescored instead of 64, and no top-K lists have to cross the chip. `rd_share` puts the table rows, int4 rows and int8 rows on the one aux port per channel. Full size (151,936 rows, 0.755 words/cycle): **808,768 cycles**, was 3.23M. Same token as the one-channel version for 512 of 512 real hidden states (original Qwen3-1.7B-Base).
  - **On-chip weights:** word p of a channel's weight loop is on chip when p % 7 == 6, 95,744 words = 192 UltraRAMs per channel, 768 in total (60% of the U250). `weight_streamer` loads them from DDR when a run starts with flags[0] = 1 (127k cycles = 0.42 ms) and keeps them across runs. The slices get 0.878 words/cycle from a 0.755 DDR. A layer at short context: 33,619 → **29,163 cycles**; at position 1,023: 44,676 → 40,195. The channel still idles ≈1,900 cycles per layer because the 256-word FIFO is full.
  - **The DDR images have a new layout** (`images.split_blob`, `accel_golden.aux_image`): images built before this date don't work with this RTL, and the first run after loading them must set flags[0]. `OCN = 0` turns the on-chip weights off; the weight blob is then in plain stream order again.
  - Synthesis per block (`syn/ooc.py`): all blocks still meet 300 MHz, the new ones at +0.70 ns or better. Total 55% of the LUTs (was 51%), 16% of the DSPs (was 14%), 61% of the UltraRAM (was under 1%).
  - Tests: new `tb/rd_share` and `tb/lm_fetch`; `ddr_model`, `v4_lmhead`, `decoder_layer`, `accel` and `kernel` extended; 2 new golden checks (channel choice in exact rationals, images read back with the RTL's addresses). `run_all.sh` has 49 lint and 42 test configurations, `mutants.sh` 49 mutants (result of the 49-mutant run not recorded).
  Still unverified: **the runs above used stand-in layer weights** (random ±1 with the real shapes; the lm_head, embedding and norms are the original Qwen3-1.7B-Base), because the NanoQuant checkpoint isn't on this machine, so the real-data tests need a run where it is. Also placement and routing with 192 UltraRAMs per slice, and the DDR rate itself (0.755 words/cycle = 14.5 GB/s is an assumption; if the board reads faster, fewer on-chip words are needed).
- 2026-12-30: **U by rows, `sign_accum` removed, and a build with 8 slices + 8 lm_head units** (user decisions). Per token at short context: 28 layers 393,012 cycles + lm_head 307,046 = **700k cycles, ≈428 tokens/s at 300 MHz** (4 + 4 at the same memory rate, 1 word/cycle per channel: ≈1.34M, ≈224 tokens/s; that column is put together from the 2-layer run and the lm_head's row count).
  - **Slice:** the 512 lanes are 16 groups of 32. A V row uses all lanes for one z; a U word serves 16 output rows with the same 32 z's, so only 16 running sums exist and a U row is padded to a multiple of 32 ranks only. Slices never exchange z's. Words per layer and slice: 24,224 (NS = 4), 12,176 (NS = 8). The z values sit in the lanes' x memory, so the tree has no x / z choice in front of it.
  - **`x_feed`:** one `in_quant` for all slices, x sent to each slice over its own 3 registers (`keep`: synthesis merged the 8 equal chains into one) and a FIFO with credits.
  - **`NCH`** (accel_core, accel_sim, paris_tb): memory channels = slices = lm_head units. 4 (default) is the U250 build; 8 has no board wrapper yet. The KV cache stays on channels 0-3. The weight layout changed: images built before this date don't work with this RTL.
  - **Area** (`OOC_NCH=8 syn/ooc.py`, per block, before placement): slice 93.0k → **22.9k LUTs**; the 8 + 8 core without memory interfaces 837k LUTs, 789k FFs, 559 BRAM, 2,255 DSPs; every block meets 300 MHz, the slowest `in_quant` at +0.44 ns. The old 4 + 4 design was 959k LUTs.
  - **Tests:** the real NanoQuant checkpoint, all 28 layers, full vocabulary, 8 + 8 (`PARIS_NCH=8 tb/paris/run.sh`): identical after every layer for all 5 prompt tokens, same token as the software model, same top scores as the 4 + 4 run of 2026-12-28. `accel` at 4 + 4 and 8 + 8, `kernel` (4 channels), `decoder_layer` at NS = 4 and 8, unit tests of the changed blocks: all pass. 21 planted bugs in or around the changed blocks: all caught.
  - **U250 build (4 + 4) at 0.755 words/cycle, every 7th word on chip:** ≈28.5k cycles per layer (was 29.2k); the first layer of a run takes 37.6k, because it loads the on-chip weights.
  Not checked: placement, routing and die crossings; the HBM interface and its real rate; the by-row 4 + 4 build on the full 28 layers; `lowrank_linear` `real_vectors` and `test_stage_a_real_vectors` (their data is not on this machine).
