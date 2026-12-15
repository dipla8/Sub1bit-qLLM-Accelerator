# cocotb 1.9 + Verilator. Run inside WSL with ~/venvs/hw active:  make
SIM ?= verilator
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(CURDIR)/smoke_add.sv
TOPLEVEL = smoke_add
MODULE = test_smoke
SIM_BUILD ?= $(HOME)/hwbuild/smoke
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall

include $(shell cocotb-config --makefiles)/Makefile.sim
