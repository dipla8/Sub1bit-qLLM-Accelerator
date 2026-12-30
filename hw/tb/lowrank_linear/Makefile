# U4 lowrank_linear (stages a-e fused, one slice). Run inside WSL with ~/venvs/hw active:
#   make FMT=F16 SHAPE=K      (Qwen3-1.7B k_proj, full rank 640)
#   make FMT=F8X SHAPE=DOWN   (down_proj, one slice's 376 ranks)
FMT ?= F16
SHAPE ?= K
SIM ?= verilator
TOPLEVEL_LANG = verilog
RTL := $(abspath $(CURDIR)/../../rtl)
VERILOG_SOURCES = $(addprefix $(RTL)/,addtree_pipe.sv sync_fifo.sv sign_addtree.sv in_quant.sv out_conv.sv x_feed.sv lowrank_slice.sv slice_reduce.sv lowrank_linear.sv)
TOPLEVEL = lowrank_linear
MODULE = test_lowrank_linear
ifeq ($(FMT),F8X)
FPARAMS = -GXW=8 -GGROUP=32 -GDZ=8 -GSHW=4
else
FPARAMS = -GXW=16 -GGROUP=0 -GDZ=0 -GSHW=1
endif
ifeq ($(SHAPE),DOWN)
SPARAMS = -GIN=6144 -GOUT=2048 -GRS=376
else
SPARAMS = -GIN=2048 -GOUT=1024 -GRS=640
endif
PARAMS = $(FPARAMS) $(SPARAMS)
export FMT SHAPE
SIM_BUILD ?= $(HOME)/hwbuild/lowrank_linear_$(FMT)_$(SHAPE)
COCOTB_RESULTS_FILE ?= $(SIM_BUILD)/results.xml
EXTRA_ARGS += -Wall $(PARAMS)
EXTRA_ARGS += -CFLAGS -DVL_VALUE_STRING_MAX_WORDS=2048

include $(shell cocotb-config --makefiles)/Makefile.sim

lint:
	verilator --lint-only -Wall $(PARAMS) --top-module $(TOPLEVEL) $(VERILOG_SOURCES)
