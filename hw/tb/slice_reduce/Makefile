# L6 slice_reduce. Run inside WSL with ~/venvs/hw active:   make    make NS=8    make lint
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,addtree_pipe.sv sync_fifo.sv slice_reduce.sv)
TOPLEVEL = slice_reduce
MODULE = test_slice_reduce
NS ?= 4
export NS
PARAMS = -GNS=$(NS)
SIM_BUILD ?= $(HOME)/hwbuild/slice_reduce_$(NS)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
