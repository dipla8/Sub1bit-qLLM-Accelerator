# L1 rmsnorm. Run inside WSL with ~/venvs/hw active:   make (N = 2048)    make N=128    make lint
N ?= 2048
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,bf16_pkg.sv sync_fifo.sv rmsnorm.sv)
TOPLEVEL = rmsnorm
MODULE = test_rmsnorm
PARAMS = -GN=$(N)
export N
SIM_BUILD ?= $(HOME)/hwbuild/rmsnorm_n$(N)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
