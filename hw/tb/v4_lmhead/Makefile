# O1 + O2 lm_head: NCH channels of v4_lmhead over vocabulary rows 0 .. NV-1. Run inside WSL with ~/venvs/hw active:
#   make    make NCH=1 NV=1024 (one channel)    make lint
NCH ?= 4
NV ?= 1150
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,addtree_pipe.sv sync_fifo.sv in_quant.sv row_dot.sv stream_topk.sv exact_max.sv \
    v4_lmhead.sv lm_head.sv)
TOPLEVEL = lm_head
MODULE = test_v4_lmhead
PARAMS = -GNV=$(NV) -GNCH=$(NCH)
export NV NCH
SIM_BUILD ?= $(HOME)/hwbuild/v4_lmhead_nch$(NCH)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
