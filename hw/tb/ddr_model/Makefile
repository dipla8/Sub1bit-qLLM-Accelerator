# M1 ddr_model + M2 weight_streamer (wrapper mem_tb.sv). Run inside WSL with ~/venvs/hw active:
#   make    make OCN=7 (every 7th weight word on chip)    make lint
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,sync_fifo.sv ddr_model.sv uram_sdp.sv weight_streamer.sv) $(CURDIR)/mem_tb.sv
TOPLEVEL = mem_tb
MODULE = test_ddr_model
OCN ?= 0
export OCN
PARAMS = -GOCN=$(OCN)
SIM_BUILD ?= $(HOME)/hwbuild/ddr_model_ocn$(OCN)
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
