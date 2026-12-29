# B1 axi_bridge alone (no model data needed). Run inside WSL with ~/venvs/hw active:   make    make NR=4    make lint
NR ?= 3
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,sync_fifo.sv axi_bridge.sv)
TOPLEVEL = axi_bridge
MODULE = test_axi_bridge
PARAMS = -GNR=$(NR)
export NR
SIM_BUILD ?= $(HOME)/hwbuild/axi_bridge_nr$(NR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
