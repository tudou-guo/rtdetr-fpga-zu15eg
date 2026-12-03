# =============================================================================
# rtdetr_v25.xdc (Implementation-only pure XDC — zero Tcl control flow)
# UltraScale+ XCZU15EG Matched BUFGCE_DIV(1)/(2) Clock Delay Group Constraint
# =============================================================================
set_property CLOCK_DELAY_GROUP rtdetr_dsp_clk_grp [get_nets -of_objects [get_pins -hierarchical -filter {NAME =~ *u_bufg_clk1x/O || NAME =~ *u_bufg_clk2x/O}]]
