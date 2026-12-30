# L7 decoder_layer on 4 simulated DDR channels (wrapper dl_tb.sv). Run inside WSL with ~/venvs/hw active:
#   make                                   functional tests, unlimited DDR bandwidth (1 word / cycle / channel)
#   make BW=755 TESTCASE=perf              M3: the U250's 0.755 words / cycle per channel
#   make BW=755 OCN=7 TESTCASE=perf        the same with every 7th weight word on chip, as in accel_u250
#   make NS=8 TESTCASE=perf                8 slices on 8 channels
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,bf16_pkg.sv addtree_pipe.sv sync_fifo.sv sign_addtree.sv \
    in_quant.sv out_conv.sv x_feed.sv lowrank_slice.sv slice_reduce.sv rmsnorm.sv rope.sv fwht.sv ew_bf16.sv attn_head.sv \
    kv_cache.sv bram_sdp.sv buf_reader.sv decoder_layer.sv ddr_model.sv uram_sdp.sv weight_streamer.sv) $(CURDIR)/dl_tb.sv
TOPLEVEL = dl_tb
MODULE = test_decoder_layer
BW ?= 1000
OCN ?= 0
NS ?= 4
export BW OCN NS
WPL_4 = 24224
WPL_8 = 12176
PARAMS = -GBWN=$(BW) -GOCN=$(OCN) -GNS=$(NS) -GWPL=$(WPL_$(NS))
SIM_BUILD ?= $(HOME)/hwbuild/decoder_layer_bw$(BW)_ocn$(OCN)_ns$(NS)
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall -Wno-UNUSEDSIGNAL $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
