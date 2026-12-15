# L5 ew_bf16. Run inside WSL with ~/venvs/hw active:   make (OP = 0, skip_add)    make OP=1 (silu_mul)    make lint
OP ?= 0
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,bf16_pkg.sv sync_fifo.sv ew_bf16.sv)
TOPLEVEL = ew_bf16
MODULE = test_ew_bf16
PARAMS = -GOP=$(OP)
export OP
SIM_BUILD ?= $(HOME)/hwbuild/ew_bf16_op$(OP)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
