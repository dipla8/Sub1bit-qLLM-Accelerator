# O5 end-to-end: accel_sim (accel_core + 4 simulated DDR channels) on the reduced model of golden/accel_golden.py.
# Run inside WSL with ~/venvs/hw active:   make     make BW=755     make OCN=0 (no weights on chip)     make NCH=8 (8 slices, 8 lm_head units)
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,bf16_pkg.sv addtree_pipe.sv sync_fifo.sv sign_addtree.sv \
    in_quant.sv out_conv.sv x_feed.sv lowrank_slice.sv slice_reduce.sv rmsnorm.sv rope.sv fwht.sv ew_bf16.sv attn_head.sv \
    kv_cache.sv bram_sdp.sv buf_reader.sv decoder_layer.sv uram_sdp.sv weight_streamer.sv embed_fetch.sv token_loop.sv \
    token_ctrl.sv row_dot.sv stream_topk.sv exact_max.sv v4_lmhead.sv lm_head.sv rope_fetch.sv rd_share.sv \
    lm_pstream.sv lm_rfetch.sv accel_core.sv ddr_model.sv \
    accel_sim.sv)
TOPLEVEL = accel_sim
MODULE = test_accel
BW ?= 1000
OCN ?= 7
NCH ?= 4
export BW OCN NCH
WPL_4 = 24224
WPL_8 = 12176
PARAMS = -GBWN=$(BW) -GNV=1152 -GOCN=$(OCN) -GNCH=$(NCH) -GWPL=$(WPL_$(NCH))
SIM_BUILD ?= $(HOME)/hwbuild/accel_bw$(BW)_ocn$(OCN)_nch$(NCH)
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
