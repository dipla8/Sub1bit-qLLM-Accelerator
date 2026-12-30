# How the RTL was pipelined for 300 MHz

> Since 2026-12-30 `sign_accum` no longer exists: U is read by rows on the shared `sign_addtree`, and one `x_feed` replaces
> the `in_quant` in every slice. The numbers for those blocks below are from before; the current ones are in `PROGRESS.md`.

Draft, 2026-12-26. Target: Alveo U250 (`xcu250-figd2104-2L-e`), 300 MHz, so 3.333 ns per cycle.

## Summary

The RTL gave the right answers but did too much work per cycle. Several blocks did a multiply, a wide shift and a
rounding step between two registers. They now do one of those per cycle.

- Every block now meets 300 MHz in per-block synthesis. The slowest is the `decoder_layer` shell at 326 MHz.
- The results have not changed. Every block is still bit-exact against the golden models.
- A full layer takes 33,690 cycles, against 33,431 before. That is 0.8% more, at the DDR speed
  expected on the U250 (0.755 words per cycle).
- This is timing **before placement**. It says nothing yet about routing or crossings between the U250's four dies.

## Results

Slack is the time left over in a 3.333 ns cycle; negative means the block misses 300 MHz.

| Block | Before | After | After, MHz |
|---|---|---|---|
| `in_quant` | −29.152 ns, 31 MHz | +0.442 ns | 346 |
| `rmsnorm` | −8.560 ns, 84 MHz | +0.570 ns | 362 |
| `v4_lmhead` shell | −0.927 ns, 235 MHz | +0.695 ns | 379 |
| `axi_bridge` (3 ports) | −0.595 ns, 255 MHz | +1.545 ns | 559 |
| `out_conv` | −0.254 ns, 279 MHz | +1.163 ns | 461 |
| `fwht` | out of memory | +0.979 ns | 425 |
| `rope` | out of memory | +0.479 ns | 350 |
| `slice_reduce` | out of memory | +1.201 ns | 469 |
| `attn_head` shell | out of memory | +1.219 ns | 473 |
| `attn_head` V lane / output lane | (part of `attn_head`) | +1.663 ns / +1.277 ns | 599 / 486 |
| `ew_bf16` add | did not finish in 280 s | +1.011 ns | 431 |
| `ew_bf16` SiLU | not measured | +0.982 ns | 425 |
| `decoder_layer` shell | +0.023 ns, 302 MHz | +0.262 ns | 326 |
| `accel_u250` shell | +0.110 ns, 310 MHz | +1.175 ns | 463 |
| `weight_streamer` with 192 UltraRAMs (new) | – | +1.301 ns | 492 |
| `lm_head` shell (new) | – | +0.695 ns | 379 |

The blocks not listed (`sign_addtree`, `sign_accum`, `lowrank_slice`, `kv_cache`, `stream_topk`, `row_dot`) reach
480 MHz or more. "Shell" means the block without its separately synthesized children. All blocks together use about
55% of the U250's LUTs, 15% of its flip-flops, 22% of its block RAM, 16% of its DSPs and 61% of its UltraRAM. Before
the 4-channel lm_head and the on-chip weights (2026-12-27) it was 51%, 14%, 22%, 14% and under 1%.

"Out of memory" means Vivado could not finish the block on this 8 GB laptop, so there is no "before" figure.

## The methods

### 1. One heavy step per stage

This is most of the work. The bf16 output path used to be a single cycle: multiply, find the leading one, shift,
round, pack. It is now:

    multiply (2 registers) -> find leading one -> shift -> pick 8 bits + round-up bit -> add round-up, pack

The two multiplier registers cost no fabric: the DSP block has them built in. The same split is used in `rmsnorm`,
`out_conv`, `rope`, `ew_bf16`, `fwht` and `attn_head`. `rope`, `ew_bf16` and `fwht` share it: the rounding and the
exact two-operand add in `bf16_pkg` are now step functions (`rnd_a..c`, `sum_a..d`) with a register after each.

### 2. Trees instead of chains

`in_quant`, `rmsnorm` and `fwht` need the largest of 32 to 128 values. The code compared them one after another, so
the delay grew with the number of values. They now use a tree with a register every two or three levels.

### 3. Doing less arithmetic

Some paths got faster because the work went away, with identical results:

- **`rmsnorm` square root.** It squared a candidate and multiplied it by the mean for every bit. It now carries a
  remainder forward and only adds, subtracts and shifts. No multiplier is left in the loop.
- **`fwht` butterflies.** Each level read lanes at a different distance, which needed a 7-way mux per lane. Now every
  level uses the same wiring (neighbours in, results to `i` and `i+64`). After 7 levels the lanes are back in order.
- **`fwht` divide by 127.** Replaced by `x * 33027 >> 22`, checked equal for every possible input.
- **`attn_head` and `fwht` reciprocals.** The reciprocal needed 18 bits only for one exact power of two. Storing it
  minus one and adding the operand back makes it fit one DSP (per half, in `attn_head`).
- **`axi_bridge` addresses.** A burst that does not end its request always stops on a 64-word boundary. The next
  address is "upper bits + 1", so the burst length no longer feeds a 58-bit adder.

### 4. Feedback loops

A loop cannot take extra registers freely, because each result feeds the next step.

- **`attn_head` accumulators** (shift, then add). A block of lanes comes back at most every second cycle, so the loop
  can take two cycles without slowing the stream.
- **`v4_lmhead` final compare.** It takes three cycles and accepts one row at a time. A row takes longer to arrive.
- **`weight_streamer` and `axi_bridge`** prepare the next burst in registered steps. A burst is up to 64 words, so
  the few extra cycles are hidden.

### 5. Memories

- Large block RAMs now use their output register (`rmsnorm`, `buf_reader`, the sigma table in `ew_bf16`). Without it
  the RAM's own delay takes a large part of the cycle.
- The `in_quant` store is one wide word per beat, so it maps to block RAM instead of 178,000 flip-flops.
- The x buffer in `lowrank_slice` is split into 16 banks with one read port each.

### 6. Block edges

Per-block timing does not check paths that enter or leave a block. `hw/syn/ooc.py` now reports them as `in`, `out` and
`thru`. That exposed two problems the normal numbers hid, both fixed with a register:

- `kv_cache` sent its write address out after 2.6 ns, with an adder still to come.
- `in_quant` multiplied straight from its input port (2.4 ns).

### 7. Between the blocks (2026-12-27)

The `in` / `out` columns still miss one case: logic in a parent, between a child's output and the parent's next register.
A child is a black box in its parent's synthesis, and Vivado has no timing start or end point there. `ooc.py --link`
puts the synthesized blocks back together and times them as one netlist. It found one failing path, now fixed:

- **`v4_lmhead` rescore multiplier: −0.287 ns (276 MHz).** The int8 score went from the FIFO in `row_dot` through a
  negation and two DSPs in one cycle. It now takes three registered steps, and so does the same pattern in the first pass.

Two more spots passed on paper but would probably not have survived placement, because the numbers before placement
assume almost no wire delay:

- **`s_pre` / `s_post` memories in `decoder_layer`.** Up to 7 block RAMs were chained without their output register.
  `bram_sdp` splits them into banks of 4,096 words with a registered output and a registered mux. A read request takes 2
  cycles longer.
- **`sign_accum` lane address.** One register drove 61,440 loads. Every 16 lanes now have their own copy of the control
  registers. (The `max_fanout` attribute did the same on paper, but synthesis then ran for over 20 minutes without
  finishing.)

## What it costs

Extra latency, in cycles. Throughput is unchanged unless noted.

| Block | Before | After | Note |
|---|---|---|---|
| `in_quant` | 6 | 12 | vector period 2·NB+2 → 2·NB+6 |
| `out_conv` | 6 | 7 | |
| `rmsnorm` | NB+34 | NB+51 | one vector at a time, so the period grows too |
| `rope` | 4 | 12 | |
| `ew_bf16` add / SiLU | 3 / 3 | 9 / 13 | |
| `fwht` bf16 / KV mode | 19 / 21 | 29 / 40 | KV heads occupy it for 24 cycles, was 15 |
| `attn_head` | 39 | 54 | still takes one KV word every cycle |

NB is the number of 32-lane beats per vector. Output FIFOs were deepened to cover the longer pipelines.

## How it was checked

- The repo's bit-exact tests, which also assert exact latency, plus longer random runs for `rmsnorm`, `rope`, `fwht`,
  `ew_bf16` and `attn_head`.
- A full layer (positions 0–2, and 16–17 across a KV block boundary) and end-to-end token generation, bit-exact.
  The host-side test (registers, interrupt, AXI memories, two runs) passes too.
- The deliberate-bug tests in `tb/mutants.sh`, updated where they targeted rewritten lines. All that ran were caught.
  The five for the layer, accelerator and kernel (`l7_*`, `o5_*`, `b1_*`) were not run. `o2_best_sticks` only shows up
  with the real lm_head data; the random test misses it, on the original RTL too.
  Without that data the script still prints CAUGHT for it, because the missing file makes the test fail.
- A new standalone test for `axi_bridge`, which had none.

**Synthetic weights.** The real checkpoint files are not on this machine. The layer and end-to-end runs used random
weights with the real shapes. The tests on real Qwen3 data (`real_*`, and the same layer tests) still need a run on the
machine that has the files.

## Still open

1. Run the real-data tests before committing.
2. Place and route. Expect some slack to disappear, mostly on paths between dies. This needs a machine with more memory.
3. The thinnest margin is the `decoder_layer` shell (+0.262 ns), at the large `s_post` memory (17,920 words of 512 bits).
   If it fails after routing, one more register after that memory is the fix.
