# Add the accel_u250 sources, simulation models and clock constraint to an existing Vivado project.
#   In the GUI, with the project open (Tcl Console):  source <repo>/hw/board/u250/setup_project.tcl
#   In batch, with the project closed in the GUI:     vivado -mode batch -source setup_project.tcl -tclargs <project.xpr>
# Sources are referenced in place, not copied, so edits in hw/rtl show up in the project. Safe to run again.
# create_project.tcl does the same for a project created from scratch.
set here [file dirname [file normalize [info script]]]
set rtl  [file normalize $here/../../rtl]
if {[current_project -quiet] eq ""} {
    if {![info exists argv] || [llength $argv] == 0} { error "Open a project first, or pass its .xpr with -tclargs." }
    open_project [lindex $argv 0]
}

# Adds the files that the fileset does not hold yet
proc add_missing {fileset files} {
    foreach f $files {
        if {![file exists $f]} { error "Missing file: $f" }
        if {[llength [get_files -quiet -of_objects [get_filesets $fileset] $f]] == 0} {
            add_files -fileset $fileset -norecurse $f
        }
    }
}

# Synthesizable RTL (same list as package_xo.tcl)
set srcs {bf16_pkg sync_fifo addtree_pipe sign_addtree sign_accum in_quant out_conv lowrank_slice slice_reduce rmsnorm
          rope fwht ew_bf16 attn_head kv_cache bram_sdp buf_reader decoder_layer uram_sdp weight_streamer embed_fetch token_loop
          token_ctrl row_dot stream_topk exact_max v4_lmhead lm_head rope_fetch rd_share lm_pstream lm_rfetch accel_core
          axi_bridge ctrl_regs accel_axi}
add_missing sources_1 [concat [lmap s $srcs { set _ $rtl/$s.sv }] [list $here/accel_u250.sv]]
set_property top accel_u250 [get_filesets sources_1]

# Simulation-only models and wrappers
add_missing sim_1 [lmap s {ddr_model axi_mem_model accel_sim kernel_sim lowrank_linear} { set _ $rtl/$s.sv }]
set_property top kernel_sim [get_filesets sim_1]

# 300 MHz ap_clk
add_missing constrs_1 [list $here/accel_u250_ooc.xdc]

# The kernel's AXI ports connect to the Vitis shell, not to pins: synthesize out of context (no I/O buffers).
set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects [get_runs synth_1]

update_compile_order -fileset sources_1
update_compile_order -fileset sim_1
puts "Set up [get_property NAME [current_project]]: part [get_property PART [current_project]],\
      top [get_property top [get_filesets sources_1]]"
