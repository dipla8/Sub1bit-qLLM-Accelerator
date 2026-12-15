# U2 sign_accum. Run inside WSL with ~/venvs/hw active:
#   make NW=2        make NW=4        make lint NW=12
NW ?= 2
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(RTL)/sign_accum.sv
TOPLEVEL = sign_accum
MODULE = test_sign_accum
PARAMS = -GNW=$(NW)
export NW
SIM_BUILD ?= $(HOME)/hwbuild/sign_accum_nw$(NW)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
# Verilator's VPI reads values through a 2048-bit buffer by default; m_y is LANES*ACCW = 20480 bits.
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
