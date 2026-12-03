// =============================================================================
// rtdetr_clk_gen.sv
// V2.5 Matched Double-Pumped Clock Generator for XCZU15EG (-2 Industrial)
//   pl_clk0 (100 MHz exact from IOPLL/15) -> MMCME4_ADV -> matched dual BUFGCE_DIV:
//     - BUFGCE_DIV(DIV=1) -> clk_2x (500 MHz @ MMCM_MULT=10, or 450 MHz @ M=9)
//     - BUFGCE_DIV(DIV=2) -> clk_1x (250 MHz @ MMCM_MULT=10, or 225 MHz @ M=9)
//   Matched BUFGCE_DIV + CLOCK_DELAY_GROUP eliminates the 127 ps BUFGCE silicon skew.
// =============================================================================
`timescale 1ns / 1ps

module rtdetr_clk_gen #(
    parameter real MMCM_MULT = 10.0  // 10.0 -> 250/500 MHz; 9.0 -> 225/450 MHz; 8.0 -> 200/400 MHz
) (
    input  logic clk_in_100m,
    input  logic rst_in_n,
    output logic clk_1x,
    output logic clk_2x,
    output logic locked,
    output logic rst_1x_n,
    output logic rst_2x_n
);

    logic clk_fb, clk_vco_out;
    logic mmcm_locked;

    MMCME4_ADV #(
        .BANDWIDTH            ("OPTIMIZED"),
        .CLKFBOUT_MULT_F      (MMCM_MULT),
        .CLKIN1_PERIOD        (10.0),      // 100.000 MHz exact integer input
        .CLKOUT0_DIVIDE_F     (2.0),       // VCO/2 -> 500 MHz (M=10) or 450 MHz (M=9)
        .DIVCLK_DIVIDE        (1),
        .STARTUP_WAIT         ("FALSE")
    ) u_mmcm (
        .CLKIN1   (clk_in_100m),
        .CLKIN2   (1'b0),
        .CLKINSEL (1'b1),
        .CLKFBIN  (clk_fb),
        .CLKFBOUT (clk_fb),
        .CLKOUT0  (clk_vco_out),
        .LOCKED   (mmcm_locked),
        .RST      (~rst_in_n),
        .PWRDWN   (1'b0),
        .DADDR    (7'd0), .DCLK(1'b0), .DEN(1'b0), .DI(16'd0), .DWE(1'b0),
        .PSCLK    (1'b0), .PSEN(1'b0), .PSINCDEC(1'b0),
        .CDDCREQ  (1'b0)
    );

    BUFGCE_DIV #(
        .BUFGCE_DIVIDE (1)
    ) u_bufg_clk2x (
        .I   (clk_vco_out),
        .CE  (1'b1),
        .CLR (1'b0),
        .O   (clk_2x)
    );

    BUFGCE_DIV #(
        .BUFGCE_DIVIDE (2)
    ) u_bufg_clk1x (
        .I   (clk_vco_out),
        .CE  (1'b1),
        .CLR (1'b0),
        .O   (clk_1x)
    );

    assign locked = mmcm_locked;

    // Synchronous reset release aligned cleanly to clk_1x and clk_2x
    (* ASYNC_REG = "TRUE" *) logic [2:0] rst1_sync;
    logic [2:0] rst2_sync;
    always_ff @(posedge clk_1x or negedge rst_in_n) begin
        if (!rst_in_n)
            rst1_sync <= 3'b000;
        else
            rst1_sync <= {rst1_sync[1:0], mmcm_locked};
    end
    always_ff @(posedge clk_2x or negedge rst_in_n) begin
        if (!rst_in_n)
            rst2_sync <= 3'b000;
        else
            rst2_sync <= {rst2_sync[1:0], rst1_sync[2]};
    end

    assign rst_1x_n = rst1_sync[2];
    assign rst_2x_n = rst2_sync[2];

endmodule
