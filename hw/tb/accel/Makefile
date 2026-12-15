# O5 end-to-end: accel_sim (accel_core + 4 simulated DDR channels) on the reduced model of golden/accel_golden.py.
# Run inside WSL with ~/venvs/hw active:   make     make BW=755
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,bf16_pkg.sv addtree_pipe.sv sync_fifo.sv sign_addtree.sv sign_accum.sv \
    in_quant.sv out_conv.sv lowrank_slice.sv slice_reduce.sv rmsnorm.sv rope.sv fwht.sv ew_bf16.sv attn_head.sv \
    kv_cache.sv buf_reader.sv decoder_layer.sv weight_streamer.sv embed_fetch.sv token_loop.sv token_ctrl.sv \
    row_dot.sv stream_topk.sv v4_lmhead.sv rope_fetch.sv lm_pstream.sv lm_rfetch.sv accel_core.sv ddr_model.sv \
    accel_sim.sv)
TOPLEVEL = accel_sim
MODULE = test_accel
BW ?= 1000
export BW
PARAMS = -GBWN=$(BW)
SIM_BUILD ?= $(HOME)/hwbuild/accel_bw$(BW)
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
