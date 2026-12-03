# =============================================================================
# build_system.tcl (V3.0 "RTD6" Hardware-Autonomous 560-DSP System)
# Build Full XCZU15EG Vivado 2021.1 Block Design + Synth + Place/Route + Bitstream
#
# V3.0 Ultra-Lean Hardware-Autonomous Architecture Highlights:
#   - ZERO external axi_dma IPs, ZERO xlconcat_irq, ZERO HLS IP, ZERO HP SmartConnects!
#   - rtdetr_accel:3.0 integrates 3x 128-bit Direct AXI4 Masters (ID_WIDTH=1, 40-bit, burst=64)
#     wired 1:1 to S_AXI_HP0_FPD (Wgt/Cmd), S_AXI_HP1_FPD (Din), S_AXI_HP2_FPD (Dout)!
#   - Single minimal 1x1 AXI-Lite control bridge (M_AXI_HPM0_LPD -> rtdetr_accel_0/s_axi_ctrl @ 0x8000_0000)
#   - HP3 + 84.1% DSP (560/3528) + 80% LUT + 3 MMCMs left 100% FREE for MIPI+DP!
#   - Strict 8-thread Clean Non-Incremental PnR (avoids Vivado 2021.1 [Vivado_Tcl 4-425]!)
#   - Automated post-route URAM write-enable LUT pin audit (dup_err == 0)!
# =============================================================================
set_param general.maxThreads 8
set part_name    "xczu15eg-ffvb1156-2-i"
set pp_phys      4       ;# 4 = B1-b V3.0 (560 DSP, 64 URAM, ~68.5K LUT)
set mmcm_mult    10.0    ;# 10.0 = 250/500 MHz exact

set script_dir   [file dirname [file normalize [info script]]]
set hw_dir       [file normalize [file join $script_dir ..]]
set repo_root    [file normalize [file join $hw_dir ..]]

set proj_dir     [file join $script_dir "rtdetr_zu15eg_proj"]
set rtl_dir      [file join $hw_dir "rtl"]
set ip_rtl_dir   [file join $hw_dir "ip_repo" "rtdetr_accel_ip"]
set pre_tcl      [file join $script_dir "set_threads8.tcl"]
set xdc_file     [file join $script_dir "rtdetr_v25.xdc"]
set ps8_preset   [file join $script_dir "ps8_zu15eg_preset.tcl"]
set rpt_dir      [file join $script_dir "reports"]
set pynq_out_dir [file join $repo_root "pynq"]

file delete -force $proj_dir
file mkdir $pynq_out_dir
file mkdir $rpt_dir

create_project -force rtdetr_zu15eg $proj_dir -part $part_name
set_property ip_repo_paths [list $ip_rtl_dir] [current_project]
update_ip_catalog -rebuild

# Add matched clock generator RTL + timing constraint (UNCHANGED V2.5/V3.0!)
add_files -norecurse [list \
    "$rtl_dir/rtdetr_clk_gen.sv" \
    "$rtl_dir/rtdetr_clk_gen_wrapper.v" \
]
add_files -fileset constrs_1 -norecurse $xdc_file
set_property USED_IN {implementation} [get_files $xdc_file]
update_compile_order -fileset sources_1

create_bd_design "design_1"

# -----------------------------------------------------------------------------
# 1. Board Zynq UltraScale+ PS8 Preset (xczu15eg-ffvb1156-2-i)
#    pl_clk0 = 100.000 MHz (IOPLL 1500 / 15 exact!) -> MMCME4_ADV -> 250/500 MHz
#    HP0 (Wgt/Cmd) + HP1 (Fmap-R) + HP2 (Fmap-W) 128-bit direct; HP3 FREE for MIPI!
# -----------------------------------------------------------------------------
source $ps8_preset

set_property -dict [list \
    CONFIG.PSU__GPIO_EMIO__PERIPHERAL__ENABLE {0} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__FPGA_PL1_ENABLE {0} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {IOPLL} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__USE__M_AXI_GP0 {0} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP5 {0} \
    CONFIG.PSU__USE__IRQ0 {1} \
    CONFIG.PSU__USE__IRQ1 {0} \
] $zynq_ultra_ps_e_0

# -----------------------------------------------------------------------------
# 2. Matched Clock Gen + Reset + V3.0 Autonomous Accelerator + 1x1 Ctrl Bridge
# -----------------------------------------------------------------------------
set clk_gen [create_bd_cell -type module -reference rtdetr_clk_gen_wrapper clk_gen_0]
set_property -dict [list CONFIG.MMCM_MULT $mmcm_mult] $clk_gen

set rst_1x [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps8_1x]

set rtdetr_0 [create_bd_cell -type ip -vlnv user.org:user:rtdetr_accel:3.0 rtdetr_accel_0]
set_property -dict [list CONFIG.PP_PHYS $pp_phys] $rtdetr_0

# Minimal 1x1 AXI4 -> AXI4-Lite Control SmartConnect (0 HP SmartConnects, 0 external DMAs!)
set smc_ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_ctrl]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_ctrl

# -----------------------------------------------------------------------------
# 3. Wire Clocks, Resets, AXI4-Lite, Direct 1:1 HP0/HP1/HP2 Masters & Direct IRQ
# -----------------------------------------------------------------------------
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]    [get_bd_pins clk_gen_0/clk_in_100m]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins clk_gen_0/rst_in_n]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_ps8_1x/ext_reset_in]
connect_bd_net [get_bd_pins clk_gen_0/locked]             [get_bd_pins rst_ps8_1x/dcm_locked]

set clk1x  [get_bd_pins clk_gen_0/clk_1x]
set rst1xn [get_bd_pins rst_ps8_1x/peripheral_aresetn]

connect_bd_net $clk1x \
    [get_bd_pins rst_ps8_1x/slowest_sync_clk] \
    [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_lpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp1_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp2_fpd_aclk] \
    [get_bd_pins rtdetr_accel_0/aclk] \
    [get_bd_pins axi_smc_ctrl/aclk]

connect_bd_net [get_bd_pins clk_gen_0/clk_2x]   [get_bd_pins rtdetr_accel_0/clk_2x]
connect_bd_net [get_bd_pins clk_gen_0/rst_2x_n] [get_bd_pins rtdetr_accel_0/rst_2x_n]

connect_bd_net $rst1xn \
    [get_bd_pins rtdetr_accel_0/aresetn] \
    [get_bd_pins axi_smc_ctrl/aresetn]

# AXI4-Lite Control Bus (HPM0_LPD -> single rtdetr_accel_0 slave @ 0x8000_0000)
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_LPD] [get_bd_intf_pins axi_smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_ctrl/M00_AXI]             [get_bd_intf_pins rtdetr_accel_0/s_axi_ctrl]

# DIRECT 1:1 High-Performance DDR4 Ports (0 external DMAs, 0 HP SmartConnects!)
connect_bd_intf_net [get_bd_intf_pins rtdetr_accel_0/m_axi_wgt]  [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
connect_bd_intf_net [get_bd_intf_pins rtdetr_accel_0/m_axi_din]  [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]
connect_bd_intf_net [get_bd_intf_pins rtdetr_accel_0/m_axi_dout] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP2_FPD]

# Direct Interrupt -> pl_ps_irq0 (no xlconcat!)
connect_bd_net [get_bd_pins rtdetr_accel_0/irq_done] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

# Fixed clean address map: rtdetr_accel_0 @ 0x8000_0000 + DDR_LOW & DDR_HIGH for all 3 Masters
assign_bd_address -target_address_space /zynq_ultra_ps_e_0/Data [get_bd_addr_segs rtdetr_accel_0/s_axi_ctrl/reg0] -offset 0x80000000 -range 0x00010000

assign_bd_address -target_address_space /rtdetr_accel_0/m_axi_wgt  [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW]  -offset 0x00000000  -range 0x80000000
assign_bd_address -target_address_space /rtdetr_accel_0/m_axi_din  [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP3/HP1_DDR_LOW]  -offset 0x00000000  -range 0x80000000
assign_bd_address -target_address_space /rtdetr_accel_0/m_axi_dout [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP4/HP2_DDR_LOW]  -offset 0x00000000  -range 0x80000000
catch { assign_bd_address -target_address_space /rtdetr_accel_0/m_axi_wgt  [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_HIGH] -offset 0x800000000 -range 0x80000000 }
catch { assign_bd_address -target_address_space /rtdetr_accel_0/m_axi_din  [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP3/HP1_DDR_HIGH] -offset 0x800000000 -range 0x80000000 }
catch { assign_bd_address -target_address_space /rtdetr_accel_0/m_axi_dout [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP4/HP2_DDR_HIGH] -offset 0x800000000 -range 0x80000000 }

# Exclude non-DDR segments (QSPI/PCIe/LPS_OCM) from all 3 AXI4 Master address spaces cleanly
foreach pair [list \
    [list /rtdetr_accel_0/m_axi_wgt  SAXIGP2] \
    [list /rtdetr_accel_0/m_axi_din  SAXIGP3] \
    [list /rtdetr_accel_0/m_axi_dout SAXIGP4] \
] {
    set as_path [lindex $pair 0]
    set gp_name [lindex $pair 1]
    foreach s [get_bd_addr_segs -quiet "zynq_ultra_ps_e_0/$gp_name/*"] {
        if {![string match "*DDR*" $s]} {
            catch { exclude_bd_addr_seg -target_address_space [get_bd_addr_spaces $as_path] $s }
        }
    }
}

validate_bd_design
save_bd_design

puts "=== PL0 Actual Freq (MHz): [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $zynq_ultra_ps_e_0] ==="

make_wrapper -files [get_files "$proj_dir/rtdetr_zu15eg.srcs/sources_1/bd/design_1/design_1.bd"] -top
add_files -norecurse "$proj_dir/rtdetr_zu15eg.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v"
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Enforce 8-thread Clean Non-Incremental Synthesis + Implementation + PhysOpt
set synth_run [get_runs synth_1]
set impl_run  [get_runs impl_1]
set_property STEPS.SYNTH_DESIGN.TCL.PRE                $pre_tcl $synth_run
set_property STEPS.OPT_DESIGN.TCL.PRE                  $pre_tcl $impl_run
set_property STEPS.PLACE_DESIGN.TCL.PRE                $pre_tcl $impl_run
set_property STEPS.PHYS_OPT_DESIGN.TCL.PRE             $pre_tcl $impl_run
set_property STEPS.ROUTE_DESIGN.TCL.PRE                $pre_tcl $impl_run
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.TCL.PRE  $pre_tcl $impl_run
set_property STEPS.WRITE_BITSTREAM.TCL.PRE             $pre_tcl $impl_run
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED          true     $impl_run
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true   $impl_run
set_property INCREMENTAL_CHECKPOINT                    ""       $impl_run
set_property AUTO_INCREMENTAL_CHECKPOINT               0        $impl_run

# Run Synthesis
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property STATUS [get_runs synth_1]] ne "synth_design Complete!"} {
    error "Synthesis failed: [get_property STATUS [get_runs synth_1]]"
}

# Run Implementation + Bitstream
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property STATUS [get_runs impl_1]] ne "write_bitstream Complete!"} {
    error "Implementation/Bitstream failed: [get_property STATUS [get_runs impl_1]]"
}

# Export PYNQ .bit + .hwh + Utilization/Timing Reports
file copy -force "$proj_dir/rtdetr_zu15eg.runs/impl_1/design_1_wrapper.bit" "$pynq_out_dir/rtdetr_zu15eg.bit"
file copy -force "$proj_dir/rtdetr_zu15eg.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh" "$pynq_out_dir/rtdetr_zu15eg.hwh"

open_run impl_1
report_utilization -file [file join $rpt_dir "utilization.rpt"]
report_utilization -hierarchical -hierarchical_depth 3 -file [file join $rpt_dir "utilization_hier.rpt"]
report_timing_summary -file [file join $rpt_dir "timing_summary.rpt"]
report_clocks -file [file join $rpt_dir "clocks.rpt"]

# Post-route automated sanity audit: verify 0 duplicate pins on all 16 Pool0/Pool1 p*_we_r_i_1 LUTs!
set dup_err 0
foreach c [lsort [get_cells -hier -filter {NAME =~ *gen_uram_bank*p0_we_r_i_1 || NAME =~ *gen_uram_bank*p1_we_r_i_1}]] {
    set in_nets {}
    foreach pin [get_pins -of_objects $c -filter {DIRECTION == IN}] {
        lappend in_nets [get_nets -of_objects $pin]
    }
    if {[llength [lsort -unique $in_nets]] != [llength $in_nets]} {
        puts "ERROR: Duplicate input net on LUT $c : $in_nets"
        incr dup_err
    }
}
puts "=== Post-Route URAM Write-Enable LUT Pin Audit: dup_err=$dup_err (expected 0) ==="
if {$dup_err > 0} {
    error "Post-route URAM LUT pin audit failed with $dup_err duplicate-input LUTs!"
}
close_project

puts "=== VIVADO V3.0 (RTD6) 560-DSP BUILD & PYNQ BITSTREAM EXPORT COMPLETED ==="
exit
