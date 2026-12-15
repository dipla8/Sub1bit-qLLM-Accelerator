# O1 + O2 v4_lmhead (one slice: rows V0 .. V0+NV-1). Run inside WSL with ~/venvs/hw active:   make    make lint
NV ?= 1024
V0 ?= 0
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,addtree_pipe.sv sync_fifo.sv in_quant.sv row_dot.sv stream_topk.sv v4_lmhead.sv)
TOPLEVEL = v4_lmhead
MODULE = test_v4_lmhead
PARAMS = -GNV=$(NV) -GV0=$(V0)
export NV V0
SIM_BUILD ?= $(HOME)/hwbuild/v4_lmhead
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
