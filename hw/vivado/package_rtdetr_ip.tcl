# =============================================================================
# package_rtdetr_ip.tcl (V3.0 "RTD6" Hardware-Autonomous 3x AXI4 Master IP)
# =============================================================================
set script_dir [file dirname [file normalize [info script]]]
set hw_dir     [file normalize [file join $script_dir ..]]
set part_name  "xczu15eg-ffvb1156-2-i"
set rtl_dir    [file join $hw_dir "rtl"]
set ip_out     [file join $hw_dir "ip_repo" "rtdetr_accel_ip"]
set tmp_proj   [file join $script_dir "pkg_tmp"]

file delete -force $ip_out
file delete -force $tmp_proj
file mkdir $ip_out

create_project -force pkg_rtdetr $tmp_proj -part $part_name

add_files -norecurse [list \
    "$rtl_dir/rtdetr_v3_isa.svh" \
    "$rtl_dir/dsp48e2_cascade_chain.sv" \
    "$rtl_dir/pe_tile_core_v2.sv" \
    "$rtl_dir/vec_post_unit.sv" \
    "$rtl_dir/onchip_mem_subsys_v2.sv" \
    "$rtl_dir/rtdetr_v3_axi_master.sv" \
    "$rtl_dir/rtdetr_accel_top.sv" \
    "$rtl_dir/rtdetr_accel_wrapper.v" \
]

set_property file_type {Verilog Header} [get_files "$rtl_dir/rtdetr_v3_isa.svh"]
set_property is_global_include true     [get_files "$rtl_dir/rtdetr_v3_isa.svh"]

set_property top rtdetr_accel_wrapper [current_fileset]
update_compile_order -fileset sources_1

ipx::package_project -root_dir $ip_out -vendor user.org -library user -taxonomy /UserIP -import_files -force
set core [ipx::current_core]
set_property name rtdetr_accel $core
set_property display_name {RT-DETRv2 V3.0 Autonomous Micro-ISA 3xAXI4 Accelerator} $core
set_property description {V3.0 RTD6: 560-DSP 250/500MHz PCIN 2:4 Sparse + Static Cmd BRAM + 3x128b Direct AXI4 Masters + Zero-Pack + Vec-Fast} $core
set_property version 3.0 $core

# Associate clk_1x (aclk) with s_axi_ctrl + 3x m_axi_* masters + aresetn, and clk_2x with rst_2x_n
ipx::associate_bus_interfaces -busif s_axi_ctrl -clock aclk $core
ipx::associate_bus_interfaces -busif m_axi_wgt  -clock aclk $core
ipx::associate_bus_interfaces -busif m_axi_din  -clock aclk $core
ipx::associate_bus_interfaces -busif m_axi_dout -clock aclk $core
ipx::associate_bus_interfaces -clock aclk   -reset aresetn  $core
ipx::associate_bus_interfaces -clock clk_2x -reset rst_2x_n $core

# Enforce IP-XACT 40-bit address spaces for all 3 AXI4 Masters
foreach m_if {m_axi_wgt m_axi_din m_axi_dout} {
    set bif [ipx::get_bus_interfaces $m_if -of_objects $core]
    if {$bif ne ""} {
        set as_name [get_property MASTER_ADDRESS_SPACE_REF $bif]
        if {$as_name ne ""} {
            set as_obj [ipx::get_address_spaces $as_name -of_objects $core]
            if {$as_obj ne ""} {
                set_property width 40 $as_obj
                set_property range 1099511627776 $as_obj ;# 1 TB (2^40)
            }
        }
    }
}

# Set IP-XACT compliant 4 KB address range for s_axi_ctrl ([11:0])
set ablk [ipx::get_address_blocks reg0 -of_objects [ipx::get_memory_maps s_axi_ctrl -of_objects $core]]
if {$ablk ne ""} {
    set_property range 4096 $ablk
}

set_property core_revision 1 $core
ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core

close_project
file delete -force $tmp_proj
puts "=== rtdetr_accel v3.0 (RTD6) IP packaged successfully at $ip_out ==="
exit
