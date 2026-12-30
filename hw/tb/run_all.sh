#!/usr/bin/env bash
# Lint every RTL unit in every configuration, then run every cocotb test. Run inside WSL:
#   bash /mnt/c/Users/konst/OneDrive/Desktop/extreme_quant/hw/tb/run_all.sh            (lint + tests)
#   bash .../hw/tb/run_all.sh lint                                                      (lint only)
# Prints one summary line per run; full logs go to ~/hwbuild/logs/.
set -uo pipefail
HW=/mnt/c/Users/konst/OneDrive/Desktop/extreme_quant/hw
RTL=$HW/rtl
LOGS=~/hwbuild/logs
mkdir -p "$LOGS"
source ~/venvs/hw/bin/activate
fail=0

lint() {  # name, top, params, files...
    local name=$1 top=$2 params=$3; shift 3
    if verilator --lint-only -Wall $params --top-module "$top" "$@" >"$LOGS/lint_$name.log" 2>&1; then
        echo "LINT PASS  $name"
    else
        echo "LINT FAIL  $name"; head -20 "$LOGS/lint_$name.log"; fail=1
    fi
}

if python3 "$HW/golden/test_golden.py" >"$LOGS/golden.log" 2>&1; then echo "GOLD PASS  $(grep -c PASS "$LOGS/golden.log") independent golden-model checks"; else echo "GOLD FAIL"; tail -5 "$LOGS/golden.log"; fail=1; fi

U1="$RTL/addtree_pipe.sv $RTL/sync_fifo.sv $RTL/sign_addtree.sv"
lint U1_F16 sign_addtree "-GXW=16 -GDZ=0 -GSHW=1" $U1
lint U1_F8X sign_addtree "-GXW=8 -GDZ=8 -GSHW=4" $U1
F16="-GXW=16 -GGROUP=0 -GDZ=0 -GSHW=1"; F8X="-GXW=8 -GGROUP=32 -GDZ=8 -GSHW=4"
lint U3a_F16 in_quant "$F16" "$RTL/sync_fifo.sv" "$RTL/in_quant.sv"
lint U3a_F8X in_quant "$F8X" "$RTL/sync_fifo.sv" "$RTL/in_quant.sv"
lint U3e out_conv "" "$RTL/sync_fifo.sv" "$RTL/out_conv.sv"
U4="$RTL/addtree_pipe.sv $RTL/sync_fifo.sv $RTL/sign_addtree.sv $RTL/in_quant.sv $RTL/out_conv.sv $RTL/x_feed.sv $RTL/lowrank_slice.sv $RTL/slice_reduce.sv $RTL/lowrank_linear.sv"
lint U4_F16_K lowrank_linear "$F16 -GIN=2048 -GOUT=1024 -GRS=640" $U4
lint U4_F8X_DOWN lowrank_linear "$F8X -GIN=6144 -GOUT=2048 -GRS=376" $U4
lint O1_K64 stream_topk "" "$RTL/stream_topk.sv"
lint O1_K1 stream_topk "-GK=1" "$RTL/stream_topk.sv"
lint O2_rowdot row_dot "" "$RTL/addtree_pipe.sv" "$RTL/sync_fifo.sv" "$RTL/row_dot.sv"
LMH="$RTL/addtree_pipe.sv $RTL/sync_fifo.sv $RTL/in_quant.sv $RTL/row_dot.sv $RTL/stream_topk.sv $RTL/exact_max.sv $RTL/v4_lmhead.sv $RTL/lm_head.sv"
lint O2_NCH4 lm_head "" $LMH
lint O2_NCH1 lm_head "-GNCH=1" $LMH
lint L4_k8v8 attn_head "" "$RTL/addtree_pipe.sv" "$RTL/sync_fifo.sv" "$RTL/in_quant.sv" "$RTL/attn_head.sv"
lint L4_k4v4 attn_head "-GKW=4 -GVW=4" "$RTL/addtree_pipe.sv" "$RTL/sync_fifo.sv" "$RTL/in_quant.sv" "$RTL/attn_head.sv"
TOK="$RTL/sync_fifo.sv $RTL/embed_fetch.sv $RTL/token_loop.sv $RTL/token_ctrl.sv"
lint O34_NL28 token_ctrl "" $TOK
lint O34_NL4 token_ctrl "-GNL=4" $TOK
B="$RTL/bf16_pkg.sv $RTL/sync_fifo.sv"
lint L1_N2048 rmsnorm "" $B "$RTL/rmsnorm.sv"
lint L1_N128 rmsnorm "-GN=128" $B "$RTL/rmsnorm.sv"
lint L2 rope "" $B "$RTL/rope.sv"
lint L3 fwht "" $B "$RTL/in_quant.sv" "$RTL/fwht.sv"
lint L5_skip ew_bf16 "-GOP=0" $B "$RTL/ew_bf16.sv"
lint L5_silu ew_bf16 "-GOP=1" $B "$RTL/ew_bf16.sv"
lint L6 slice_reduce "" "$RTL/addtree_pipe.sv" "$RTL/sync_fifo.sv" "$RTL/slice_reduce.sv"
lint L4_kv kv_cache "" "$RTL/kv_cache.sv"
lint M1 ddr_model "" "$RTL/sync_fifo.sv" "$RTL/ddr_model.sv"
WS="$RTL/sync_fifo.sv $RTL/uram_sdp.sv $RTL/weight_streamer.sv"
lint M2 weight_streamer "" $WS
lint M2_oc7 weight_streamer "-GNWORDS=670208 -GOCN=7" $WS
lint L7_bufrd buf_reader "" "$RTL/sync_fifo.sv" "$RTL/buf_reader.sv"
lint L7_bram bram_sdp "-GDEPTH=17920" "$RTL/bram_sdp.sv"
L7="$B $RTL/addtree_pipe.sv $RTL/sign_addtree.sv $RTL/in_quant.sv $RTL/out_conv.sv $RTL/x_feed.sv $RTL/lowrank_slice.sv $RTL/slice_reduce.sv $RTL/rmsnorm.sv $RTL/rope.sv $RTL/fwht.sv $RTL/ew_bf16.sv $RTL/attn_head.sv $RTL/kv_cache.sv $RTL/bram_sdp.sv $RTL/buf_reader.sv"
lint L7_NL28 decoder_layer "" $L7 "$RTL/decoder_layer.sv"
lint L7_NL2 decoder_layer "-GNL=2 -GPMAX=64 -GAW=17 -GKVBASE=98304" $L7 "$RTL/decoder_layer.sv"
lint O5_ropef rope_fetch "" "$RTL/rope_fetch.sv"
lint O5_pstream lm_pstream "" "$RTL/lm_pstream.sv"
lint O5_pstream_full lm_pstream "-GNV=37984" "$RTL/lm_pstream.sv"
lint O5_rfetch lm_rfetch "-GLGS=2" "$RTL/sync_fifo.sv" "$RTL/lm_rfetch.sv"
lint O5_share rd_share "" "$RTL/sync_fifo.sv" "$RTL/rd_share.sv"
CORE="$L7 $RTL/decoder_layer.sv $RTL/uram_sdp.sv $RTL/weight_streamer.sv $RTL/embed_fetch.sv $RTL/token_loop.sv $RTL/token_ctrl.sv $RTL/row_dot.sv $RTL/stream_topk.sv $RTL/exact_max.sv $RTL/v4_lmhead.sv $RTL/lm_head.sv $RTL/rope_fetch.sv $RTL/rd_share.sv $RTL/lm_pstream.sv $RTL/lm_rfetch.sv $RTL/accel_core.sv"
lint O5_core_fullvocab accel_core "-GNV=151936 -GAW=26" $CORE
lint O5_core_nooc accel_core "-GNV=151936 -GAW=26 -GOCN=0" $CORE
lint O5_core_nch8 accel_core "-GNV=151936 -GAW=26 -GOCN=0 -GNCH=8 -GWPL=12176" $CORE
lint O5_sim accel_sim "" $CORE "$RTL/ddr_model.sv" "$RTL/accel_sim.sv"
lint B1_bridge3 axi_bridge "" "$RTL/sync_fifo.sv" "$RTL/axi_bridge.sv"
lint B1_bridge4 axi_bridge "-GNR=4" "$RTL/sync_fifo.sv" "$RTL/axi_bridge.sv"
lint B1_regs ctrl_regs "" "$RTL/ctrl_regs.sv"
lint B1_memmodel axi_mem_model "" "$RTL/axi_mem_model.sv"
lint B1_kernel_sim kernel_sim "" $CORE "$RTL/axi_bridge.sv" "$RTL/ctrl_regs.sv" "$RTL/accel_axi.sv" "$RTL/axi_mem_model.sv" "$RTL/kernel_sim.sv"
lint B1_u250 accel_u250 "" $CORE "$RTL/axi_bridge.sv" "$RTL/ctrl_regs.sv" "$RTL/accel_axi.sv" "$HW/board/u250/accel_u250.sv"
[ "${1:-}" = lint ] && exit $fail

test() {  # name, dir, make args...
    local name=$1 dir=$2; shift 2
    make -C "$HW/tb/$dir" "$@" >"$LOGS/test_$name.log" 2>&1
    local summary
    summary=$(grep -E "TESTS=[0-9]+ PASS=[0-9]+ FAIL=[0-9]+" "$LOGS/test_$name.log" | tail -1 | sed 's/[* ]\+/ /g')
    if [ -n "$summary" ] && echo "$summary" | grep -q "FAIL=0"; then
        echo "TEST PASS  $name: $summary"
    else
        echo "TEST FAIL  $name: ${summary:-no summary (build error?)}"; grep -E "FAIL|Error|error|assert" "$LOGS/test_$name.log" | head -20; fail=1
    fi
}

test U1_F16 sign_addtree FMT=F16
test U1_F8X sign_addtree FMT=F8X
test U3a_F16 in_quant FMT=F16
test U3a_F8X in_quant FMT=F8X
test U3e out_conv
for f in F16 F8X; do for s in K DOWN; do test "U4_${f}_$s" lowrank_linear FMT=$f SHAPE=$s; done; done
test O1_K64 stream_topk K=64
test O1_K1 stream_topk K=1
test O2_NCH4 v4_lmhead
test O2_NCH1 v4_lmhead NCH=1 NV=1024
test L4_k8v8 attn_head KW=8 VW=8
test L4_k4v4 attn_head KW=4 VW=4
test O34_NL4 token_ctrl NL=4
test O34_NL28 token_ctrl NL=28
test L1_N2048 rmsnorm N=2048
test L1_N128 rmsnorm N=128
test L2 rope
test L3 fwht
test L5_skip ew_bf16 OP=0
test L5_silu ew_bf16 OP=1
test L6 slice_reduce
test L6_ns8 slice_reduce NS=8
test L4_kv kv_cache
test M12 ddr_model
test M12_oc7 ddr_model OCN=7
test O5_share rd_share
test O5_lmfetch lm_fetch
test O5_lmfetch_256 lm_fetch NVC=256
test L7_bufrd buf_reader
test L7_bufrd_rl1 buf_reader RL=1
test L7 decoder_layer TESTCASE=layers_from_empty_cache,cache_block_boundary
test L7_ns8 decoder_layer NS=8 TESTCASE=cache_block_boundary
test M3_bw755 decoder_layer BW=755 TESTCASE=perf
test M3_bw755_oc7 decoder_layer BW=755 OCN=7 TESTCASE=perf
test O5 accel
test O5_nch8 accel NCH=8 OCN=0
test B1_bridge3 axi_bridge
test B1_bridge4 axi_bridge NR=4
test B1 kernel
exit $fail
