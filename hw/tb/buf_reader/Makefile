# buf_reader + bram_sdp (wrapper br_tb.sv). Run inside WSL with ~/venvs/hw active:
#   make    make RL=1 (plain RAM)    make lint
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,sync_fifo.sv bram_sdp.sv buf_reader.sv) $(CURDIR)/br_tb.sv
TOPLEVEL = br_tb
MODULE = test_buf_reader
RL ?= 3
export RL
PARAMS = -GRL=$(RL)
SIM_BUILD ?= $(HOME)/hwbuild/buf_reader_rl$(RL)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
