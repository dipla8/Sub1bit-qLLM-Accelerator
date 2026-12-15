# O1 stream_topk. Run inside WSL with ~/venvs/hw active:   make K=64    make K=1 (streaming argmax)
K ?= 64
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(RTL)/stream_topk.sv
TOPLEVEL = stream_topk
MODULE = test_stream_topk
PARAMS = -GK=$(K)
export K
SIM_BUILD ?= $(HOME)/hwbuild/stream_topk_k$(K)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
