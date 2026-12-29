# O5 rd_share: 3 readers on one DDR read port. Run inside WSL with ~/venvs/hw active:   make    make lint
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,sync_fifo.sv rd_share.sv)
TOPLEVEL = rd_share
MODULE = test_rd_share
SIM_BUILD ?= $(HOME)/hwbuild/rd_share
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
