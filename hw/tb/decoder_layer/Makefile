# L7 decoder_layer on 4 simulated DDR channels (wrapper dl_tb.sv). Run inside WSL with ~/venvs/hw active:
#   make                                   functional tests, unlimited DDR bandwidth (1 word / cycle / channel)
#   make BW=755 TESTCASE=perf              M3: the U250's 0.755 words / cycle per channel
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,bf16_pkg.sv addtree_pipe.sv sync_fifo.sv sign_addtree.sv sign_accum.sv \
    in_quant.sv out_conv.sv lowrank_slice.sv slice_reduce.sv rmsnorm.sv rope.sv fwht.sv ew_bf16.sv attn_head.sv \
    kv_cache.sv buf_reader.sv decoder_layer.sv ddr_model.sv weight_streamer.sv) $(CURDIR)/dl_tb.sv
TOPLEVEL = dl_tb
MODULE = test_decoder_layer
BW ?= 1000
export BW
PARAMS = -GBWN=$(BW)
SIM_BUILD ?= $(HOME)/hwbuild/decoder_layer_bw$(BW)
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall -Wno-UNUSEDSIGNAL $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
