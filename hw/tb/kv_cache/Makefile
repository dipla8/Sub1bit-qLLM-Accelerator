# L4 kv_cache on a ddr_model channel (wrapper kv_tb.sv). Run inside WSL with ~/venvs/hw active:   make    make lint
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,sync_fifo.sv ddr_model.sv kv_cache.sv) $(CURDIR)/kv_tb.sv
TOPLEVEL = kv_tb
MODULE = test_kv_cache
PARAMS =
SIM_BUILD ?= $(HOME)/hwbuild/kv_cache
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
