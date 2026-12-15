# O3 + O4 token_ctrl with mock engines. Run inside WSL with ~/venvs/hw active:   make    make NL=28    make lint
NL ?= 4
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,sync_fifo.sv embed_fetch.sv token_loop.sv token_ctrl.sv)
TOPLEVEL = token_ctrl
MODULE = test_token_ctrl
PARAMS = -GNL=$(NL)
export NL
SIM_BUILD ?= $(HOME)/hwbuild/token_ctrl_nl$(NL)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
