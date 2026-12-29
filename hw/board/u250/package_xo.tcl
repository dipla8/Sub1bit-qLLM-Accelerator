# B1: package accel_u250 as a Vitis RTL kernel (.xo). Untested until Vivado/Vitis exist.
#   vivado -mode batch -source package_xo.tcl -tclargs <out.xo> <part, e.g. xcu250-figd2104-2L-e>
set xo   [lindex $argv 0]
set part [lindex $argv 1]
set here [file dirname [file normalize [info script]]]
set rtl  [file normalize $here/../../rtl]
create_project -force kpack ./kpack -part $part
set srcs {bf16_pkg sync_fifo addtree_pipe sign_addtree sign_accum in_quant out_conv lowrank_slice slice_reduce rmsnorm
          rope fwht ew_bf16 attn_head kv_cache bram_sdp buf_reader decoder_layer uram_sdp weight_streamer embed_fetch token_loop
          token_ctrl row_dot stream_topk exact_max v4_lmhead lm_head rope_fetch rd_share lm_pstream lm_rfetch accel_core
          axi_bridge ctrl_regs accel_axi}
foreach s $srcs { add_files -norecurse $rtl/$s.sv }
add_files -norecurse $here/accel_u250.sv
set_property top accel_u250 [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir ./kpack/ip -vendor extreme_quant -library kernel -taxonomy /KernelIP -import_files -set_current false
ipx::unload_core ./kpack/ip/component.xml
ipx::edit_ip_in_project -upgrade true -name tmp_edit -directory ./kpack/tmp ./kpack/ip/component.xml
set core [ipx::current_core]
foreach b {m00_axi m01_axi m02_axi m03_axi s_axi_control} { ipx::associate_bus_interfaces -busif $b -clock ap_clk $core }
set_property sdx_kernel true $core
set_property sdx_kernel_type rtl $core
set_property ipi_drc {ignore_freq_hz true} $core
ipx::update_checksums $core
ipx::save_core $core
close_project -delete
package_xo -force -xo_path $xo -kernel_name accel_u250 -ip_directory ./kpack/ip -kernel_xml $here/kernel.xml
