# Create a Vivado project for the accel_u250 kernel top (RTL + out-of-context clock constraint).
#   vivado -mode batch -source create_project.tcl [-tclargs <project dir> <part>]
# Defaults: <repo>/vivado (git-ignored) and the Alveo U250 part. Needs the U250 device files in the Vivado install.
# Sources are referenced in place, not copied, so edits in hw/rtl show up in the project.
set here [file dirname [file normalize [info script]]]
set rtl  [file normalize $here/../../rtl]
set dir  [file normalize $here/../../../vivado]
set part xcu250-figd2104-2L-e
if {[llength $argv] > 0} { set dir  [file normalize [lindex $argv 0]] }
if {[llength $argv] > 1} { set part [lindex $argv 1] }

if {[llength [get_parts -quiet $part]] == 0} {
    error "Part $part is not in this Vivado install. Add its device support (Help > Add Design Tools or Devices)."
}
if {[file exists $dir/accel_u250.xpr]} { error "$dir/accel_u250.xpr already exists; move or delete it first." }

create_project accel_u250 $dir -part $part

# Synthesizable RTL (same list as package_xo.tcl)
set srcs {bf16_pkg sync_fifo addtree_pipe sign_addtree sign_accum in_quant out_conv lowrank_slice slice_reduce rmsnorm
          rope fwht ew_bf16 attn_head kv_cache bram_sdp buf_reader decoder_layer uram_sdp weight_streamer embed_fetch token_loop
          token_ctrl row_dot stream_topk exact_max v4_lmhead lm_head rope_fetch rd_share lm_pstream lm_rfetch accel_core
          axi_bridge ctrl_regs accel_axi}
foreach s $srcs { add_files -norecurse $rtl/$s.sv }
add_files -norecurse $here/accel_u250.sv
set_property top accel_u250 [current_fileset]

# Simulation-only models and wrappers
foreach s {ddr_model axi_mem_model accel_sim kernel_sim lowrank_linear} {
    add_files -fileset sim_1 -norecurse $rtl/$s.sv
}
set_property top kernel_sim [get_filesets sim_1]

add_files -fileset constrs_1 -norecurse $here/accel_u250_ooc.xdc

# The kernel's AXI ports connect to the Vitis shell, not to pins: synthesize out of context (no I/O buffers).
set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects [get_runs synth_1]

update_compile_order -fileset sources_1
update_compile_order -fileset sim_1
puts "Created $dir/accel_u250.xpr (part $part, top [get_property top [current_fileset]])"
