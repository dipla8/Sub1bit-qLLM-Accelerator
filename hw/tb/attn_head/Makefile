# L4 attn_head. Run inside WSL with ~/venvs/hw active:   make (KW = VW = 8)    make KW=4 VW=4    make lint
KW ?= 8
VW ?= 8
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,addtree_pipe.sv sync_fifo.sv in_quant.sv attn_head.sv)
TOPLEVEL = attn_head
MODULE = test_attn_head
PARAMS = -GKW=$(KW) -GVW=$(VW)
export KW VW
SIM_BUILD ?= $(HOME)/hwbuild/attn_head_k$(KW)v$(VW)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
