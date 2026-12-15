# U1 sign_addtree. Run inside WSL with ~/venvs/hw active:
#   make FMT=F16        make FMT=F8X        make lint FMT=F8X
FMT ?= F16
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(RTL)/addtree_pipe.sv $(RTL)/sync_fifo.sv $(RTL)/sign_addtree.sv
TOPLEVEL = sign_addtree
MODULE = test_sign_addtree
ifeq ($(FMT),F8X)
  PARAMS = -GXW=8 -GGROUP=32 -GDZ=8 -GSHW=4
else
  PARAMS = -GXW=16 -GGROUP=512 -GDZ=0 -GSHW=1
endif
export FMT
SIM_BUILD ?= $(HOME)/hwbuild/sign_addtree_$(FMT)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
# Verilator's VPI moves values through a 2048-bit buffer by default; s_x is up to LANES*16 = 8192 bits.
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
