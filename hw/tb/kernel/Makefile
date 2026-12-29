# B1 board layer: kernel_sim (accel_axi = the RTL kernel, on 4 AXI4 memory models with random ready stalls,
# interleaved R beats and delayed write visibility) on the reduced model of golden/accel_golden.py.
# Run inside WSL with ~/venvs/hw active:   make
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,bf16_pkg.sv addtree_pipe.sv sync_fifo.sv sign_addtree.sv sign_accum.sv \
    in_quant.sv out_conv.sv lowrank_slice.sv slice_reduce.sv rmsnorm.sv rope.sv fwht.sv ew_bf16.sv attn_head.sv \
    kv_cache.sv bram_sdp.sv buf_reader.sv decoder_layer.sv uram_sdp.sv weight_streamer.sv embed_fetch.sv token_loop.sv \
    token_ctrl.sv row_dot.sv stream_topk.sv exact_max.sv v4_lmhead.sv lm_head.sv rope_fetch.sv rd_share.sv \
    lm_pstream.sv lm_rfetch.sv accel_core.sv axi_bridge.sv \
    ctrl_regs.sv accel_axi.sv axi_mem_model.sv kernel_sim.sv)
TOPLEVEL = kernel_sim
MODULE = test_kernel
SIM_BUILD ?= $(HOME)/hwbuild/kernel
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
PARAMS = -GNV=1152
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
