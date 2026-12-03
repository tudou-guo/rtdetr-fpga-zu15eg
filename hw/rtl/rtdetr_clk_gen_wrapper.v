// =============================================================================
// rtdetr_clk_gen_wrapper.v
// Pure Verilog-2001 BD Module Reference Wrapper for rtdetr_clk_gen.sv
// =============================================================================
`timescale 1ns / 1ps

module rtdetr_clk_gen_wrapper #(
    parameter real    MMCM_MULT = 10.0  // 10.0 -> 250/500 MHz, 9.0 -> 225/450 MHz
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk_in_100m CLK" *)
    input  wire clk_in_100m,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_in_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire rst_in_n,

    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk_1x CLK" *)
    (* X_INTERFACE_PARAMETER = "FREQ_HZ 250000000" *)
    output wire clk_1x,

    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk_2x CLK" *)
    (* X_INTERFACE_PARAMETER = "FREQ_HZ 500000000, ASSOCIATED_RESET rst_2x_n" *)
    output wire clk_2x,

    output wire locked,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_1x_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    output wire rst_1x_n,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_2x_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    output wire rst_2x_n
);

    rtdetr_clk_gen #(
        .MMCM_MULT (MMCM_MULT)
    ) u_clk_gen (
        .clk_in_100m (clk_in_100m),
        .rst_in_n    (rst_in_n),
        .clk_1x      (clk_1x),
        .clk_2x      (clk_2x),
        .locked      (locked),
        .rst_1x_n    (rst_1x_n),
        .rst_2x_n    (rst_2x_n)
    );

endmodule
