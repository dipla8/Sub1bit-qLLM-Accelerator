# O5 lm_pstream + lm_rfetch + rd_share on one simulated DDR channel (wrapper lmf_tb.sv). Run inside WSL with
# ~/venvs/hw active:   make    make NVC=256 (full last group)    make lint
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,sync_fifo.sv ddr_model.sv rd_share.sv lm_pstream.sv lm_rfetch.sv) $(CURDIR)/lmf_tb.sv
TOPLEVEL = lmf_tb
MODULE = test_lm_fetch
NVC ?= 288
export NVC
PARAMS = -GNVC=$(NVC)
SIM_BUILD ?= $(HOME)/hwbuild/lm_fetch_nvc$(NVC)
IMGDIR ?= $(SIM_BUILD)/img
export IMGDIR
PLUSARGS += +IMGDIR=$(IMGDIR)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
