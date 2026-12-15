# U3a in_quant. Run inside WSL with ~/venvs/hw active:   make FMT=F16    make FMT=F8X    make lint FMT=F8X
FMT ?= F16
IN ?= 2048
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(RTL)/sync_fifo.sv $(RTL)/in_quant.sv
TOPLEVEL = in_quant
MODULE = test_in_quant
ifeq ($(FMT),F8X)
PARAMS = -GIN=$(IN) -GXW=8 -GGROUP=32 -GDZ=8 -GSHW=4
else
PARAMS = -GIN=$(IN) -GXW=16 -GGROUP=0 -GDZ=0 -GSHW=1
endif
export FMT IN
SIM_BUILD ?= $(HOME)/hwbuild/in_quant_$(FMT)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
