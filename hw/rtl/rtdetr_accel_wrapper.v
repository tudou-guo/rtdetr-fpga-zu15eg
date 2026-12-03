// =============================================================================
// rtdetr_accel_wrapper.v
// V3.0 ("RTD6") Pure Verilog-2001 Top-Level Wrapper for Vivado 2021.1 IP Packager & BD
// Exposes IP-XACT clean:
//   - 4 KB AXI4-Lite Control Slave (s_axi_ctrl, [11:0])
//   - 3 x 128-bit Direct AXI4 Masters (ID_WIDTH=1, ADDR_WIDTH=40, MAX_BURST=64):
//       * m_axi_wgt  (READ_ONLY  -> S_AXI_HP0_FPD)
//       * m_axi_din  (READ_ONLY  -> S_AXI_HP1_FPD)
//       * m_axi_dout (WRITE_ONLY -> S_AXI_HP2_FPD)
//   - Phase-aligned 250/500 MHz clocks (aclk / clk_2x) + irq_done
// Default PP_PHYS=4 -> B1-b V3.0 (560 DSP, 64 URAM, ~68.5K LUT, 20-23+ FPS)
// =============================================================================
`timescale 1ns / 1ps

module rtdetr_accel_wrapper #(
    parameter integer PP_PHYS = 4
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi_ctrl:m_axi_wgt:m_axi_din:m_axi_dout, ASSOCIATED_RESET aresetn" *)
    input  wire         aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire         aresetn,

    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk_2x CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst_2x_n" *)
    input  wire         clk_2x,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_2x_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire         rst_2x_n,

    // 4 KB AXI4-Lite Control Interface (IP-XACT compliant [11:0])
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl AWADDR" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 12" *)
    input  wire [11:0]  s_axi_ctrl_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl AWVALID" *)
    input  wire         s_axi_ctrl_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl AWREADY" *)
    output wire         s_axi_ctrl_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WDATA" *)
    input  wire [31:0]  s_axi_ctrl_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WSTRB" *)
    input  wire [3:0]   s_axi_ctrl_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WVALID" *)
    input  wire         s_axi_ctrl_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WREADY" *)
    output wire         s_axi_ctrl_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl BRESP" *)
    output wire [1:0]   s_axi_ctrl_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl BVALID" *)
    output wire         s_axi_ctrl_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl BREADY" *)
    input  wire         s_axi_ctrl_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl ARADDR" *)
    input  wire [11:0]  s_axi_ctrl_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl ARVALID" *)
    input  wire         s_axi_ctrl_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl ARREADY" *)
    output wire         s_axi_ctrl_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RDATA" *)
    output wire [31:0]  s_axi_ctrl_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RRESP" *)
    output wire [1:0]   s_axi_ctrl_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RVALID" *)
    output wire         s_axi_ctrl_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RREADY" *)
    input  wire         s_axi_ctrl_rready,

    // HP0: 128-bit Read-Only AXI4 Master (Weights / Index / Param / LUT / Cmd Load)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARID" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4, READ_WRITE_MODE READ_ONLY, DATA_WIDTH 128, ADDR_WIDTH 40, ID_WIDTH 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 64, NUM_READ_OUTSTANDING 8" *)
    output wire [0:0]   m_axi_wgt_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARADDR" *)
    output wire [39:0]  m_axi_wgt_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARLEN" *)
    output wire [7:0]   m_axi_wgt_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARSIZE" *)
    output wire [2:0]   m_axi_wgt_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARBURST" *)
    output wire [1:0]   m_axi_wgt_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARLOCK" *)
    output wire [0:0]   m_axi_wgt_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARCACHE" *)
    output wire [3:0]   m_axi_wgt_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARPROT" *)
    output wire [2:0]   m_axi_wgt_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARQOS" *)
    output wire [3:0]   m_axi_wgt_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARVALID" *)
    output wire         m_axi_wgt_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt ARREADY" *)
    input  wire         m_axi_wgt_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt RID" *)
    input  wire [0:0]   m_axi_wgt_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt RDATA" *)
    input  wire [127:0] m_axi_wgt_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt RRESP" *)
    input  wire [1:0]   m_axi_wgt_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt RLAST" *)
    input  wire         m_axi_wgt_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt RVALID" *)
    input  wire         m_axi_wgt_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wgt RREADY" *)
    output wire         m_axi_wgt_rready,

    // HP1: 128-bit Read-Only AXI4 Master (2D Feature Strip Ingress + Zero-Pack)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARID" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4, READ_WRITE_MODE READ_ONLY, DATA_WIDTH 128, ADDR_WIDTH 40, ID_WIDTH 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 64, NUM_READ_OUTSTANDING 8" *)
    output wire [0:0]   m_axi_din_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARADDR" *)
    output wire [39:0]  m_axi_din_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARLEN" *)
    output wire [7:0]   m_axi_din_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARSIZE" *)
    output wire [2:0]   m_axi_din_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARBURST" *)
    output wire [1:0]   m_axi_din_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARLOCK" *)
    output wire [0:0]   m_axi_din_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARCACHE" *)
    output wire [3:0]   m_axi_din_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARPROT" *)
    output wire [2:0]   m_axi_din_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARQOS" *)
    output wire [3:0]   m_axi_din_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARVALID" *)
    output wire         m_axi_din_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din ARREADY" *)
    input  wire         m_axi_din_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din RID" *)
    input  wire [0:0]   m_axi_din_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din RDATA" *)
    input  wire [127:0] m_axi_din_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din RRESP" *)
    input  wire [1:0]   m_axi_din_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din RLAST" *)
    input  wire         m_axi_din_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din RVALID" *)
    input  wire         m_axi_din_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_din RREADY" *)
    output wire         m_axi_din_rready,

    // HP2: 128-bit Write-Only AXI4 Master (2D Feature Strip Egress + ArgMax20)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWID" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4, READ_WRITE_MODE WRITE_ONLY, DATA_WIDTH 128, ADDR_WIDTH 40, ID_WIDTH 1, SUPPORTS_NARROW_BURST 0, MAX_BURST_LENGTH 64, NUM_WRITE_OUTSTANDING 8" *)
    output wire [0:0]   m_axi_dout_awid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWADDR" *)
    output wire [39:0]  m_axi_dout_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWLEN" *)
    output wire [7:0]   m_axi_dout_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWSIZE" *)
    output wire [2:0]   m_axi_dout_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWBURST" *)
    output wire [1:0]   m_axi_dout_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWLOCK" *)
    output wire [0:0]   m_axi_dout_awlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWCACHE" *)
    output wire [3:0]   m_axi_dout_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWPROT" *)
    output wire [2:0]   m_axi_dout_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWQOS" *)
    output wire [3:0]   m_axi_dout_awqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWVALID" *)
    output wire         m_axi_dout_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout AWREADY" *)
    input  wire         m_axi_dout_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout WDATA" *)
    output wire [127:0] m_axi_dout_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout WSTRB" *)
    output wire [15:0]  m_axi_dout_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout WLAST" *)
    output wire         m_axi_dout_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout WVALID" *)
    output wire         m_axi_dout_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout WREADY" *)
    input  wire         m_axi_dout_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout BID" *)
    input  wire [0:0]   m_axi_dout_bid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout BRESP" *)
    input  wire [1:0]   m_axi_dout_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout BVALID" *)
    input  wire         m_axi_dout_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dout BREADY" *)
    output wire         m_axi_dout_bready,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_done INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire         irq_done
);

    rtdetr_accel_top #(
        .PP_PHYS (PP_PHYS),
        .OCP     (32),
        .ICP_NZ  (8)
    ) u_rtdetr_accel_top (
        .aclk               (aclk),
        .aresetn            (aresetn),
        .clk_2x             (clk_2x),
        .rst_2x_n           (rst_2x_n),
        .s_axi_ctrl_awaddr  (s_axi_ctrl_awaddr),
        .s_axi_ctrl_awvalid (s_axi_ctrl_awvalid),
        .s_axi_ctrl_awready (s_axi_ctrl_awready),
        .s_axi_ctrl_wdata   (s_axi_ctrl_wdata),
        .s_axi_ctrl_wstrb   (s_axi_ctrl_wstrb),
        .s_axi_ctrl_wvalid  (s_axi_ctrl_wvalid),
        .s_axi_ctrl_wready  (s_axi_ctrl_wready),
        .s_axi_ctrl_bresp   (s_axi_ctrl_bresp),
        .s_axi_ctrl_bvalid  (s_axi_ctrl_bvalid),
        .s_axi_ctrl_bready  (s_axi_ctrl_bready),
        .s_axi_ctrl_araddr  (s_axi_ctrl_araddr),
        .s_axi_ctrl_arvalid (s_axi_ctrl_arvalid),
        .s_axi_ctrl_arready (s_axi_ctrl_arready),
        .s_axi_ctrl_rdata   (s_axi_ctrl_rdata),
        .s_axi_ctrl_rresp   (s_axi_ctrl_rresp),
        .s_axi_ctrl_rvalid  (s_axi_ctrl_rvalid),
        .s_axi_ctrl_rready  (s_axi_ctrl_rready),
        .m_axi_wgt_arid     (m_axi_wgt_arid),
        .m_axi_wgt_araddr   (m_axi_wgt_araddr),
        .m_axi_wgt_arlen    (m_axi_wgt_arlen),
        .m_axi_wgt_arsize   (m_axi_wgt_arsize),
        .m_axi_wgt_arburst  (m_axi_wgt_arburst),
        .m_axi_wgt_arlock   (m_axi_wgt_arlock),
        .m_axi_wgt_arcache  (m_axi_wgt_arcache),
        .m_axi_wgt_arprot   (m_axi_wgt_arprot),
        .m_axi_wgt_arqos    (m_axi_wgt_arqos),
        .m_axi_wgt_arvalid  (m_axi_wgt_arvalid),
        .m_axi_wgt_arready  (m_axi_wgt_arready),
        .m_axi_wgt_rid      (m_axi_wgt_rid),
        .m_axi_wgt_rdata    (m_axi_wgt_rdata),
        .m_axi_wgt_rresp    (m_axi_wgt_rresp),
        .m_axi_wgt_rlast    (m_axi_wgt_rlast),
        .m_axi_wgt_rvalid   (m_axi_wgt_rvalid),
        .m_axi_wgt_rready   (m_axi_wgt_rready),
        .m_axi_din_arid     (m_axi_din_arid),
        .m_axi_din_araddr   (m_axi_din_araddr),
        .m_axi_din_arlen    (m_axi_din_arlen),
        .m_axi_din_arsize   (m_axi_din_arsize),
        .m_axi_din_arburst  (m_axi_din_arburst),
        .m_axi_din_arlock   (m_axi_din_arlock),
        .m_axi_din_arcache  (m_axi_din_arcache),
        .m_axi_din_arprot   (m_axi_din_arprot),
        .m_axi_din_arqos    (m_axi_din_arqos),
        .m_axi_din_arvalid  (m_axi_din_arvalid),
        .m_axi_din_arready  (m_axi_din_arready),
        .m_axi_din_rid      (m_axi_din_rid),
        .m_axi_din_rdata    (m_axi_din_rdata),
        .m_axi_din_rresp    (m_axi_din_rresp),
        .m_axi_din_rlast    (m_axi_din_rlast),
        .m_axi_din_rvalid   (m_axi_din_rvalid),
        .m_axi_din_rready   (m_axi_din_rready),
        .m_axi_dout_awid    (m_axi_dout_awid),
        .m_axi_dout_awaddr  (m_axi_dout_awaddr),
        .m_axi_dout_awlen   (m_axi_dout_awlen),
        .m_axi_dout_awsize  (m_axi_dout_awsize),
        .m_axi_dout_awburst (m_axi_dout_awburst),
        .m_axi_dout_awlock  (m_axi_dout_awlock),
        .m_axi_dout_awcache (m_axi_dout_awcache),
        .m_axi_dout_awprot  (m_axi_dout_awprot),
        .m_axi_dout_awqos   (m_axi_dout_awqos),
        .m_axi_dout_awvalid (m_axi_dout_awvalid),
        .m_axi_dout_awready (m_axi_dout_awready),
        .m_axi_dout_wdata   (m_axi_dout_wdata),
        .m_axi_dout_wstrb   (m_axi_dout_wstrb),
        .m_axi_dout_wlast   (m_axi_dout_wlast),
        .m_axi_dout_wvalid  (m_axi_dout_wvalid),
        .m_axi_dout_wready  (m_axi_dout_wready),
        .m_axi_dout_bid     (m_axi_dout_bid),
        .m_axi_dout_bresp   (m_axi_dout_bresp),
        .m_axi_dout_bvalid  (m_axi_dout_bvalid),
        .m_axi_dout_bready  (m_axi_dout_bready),
        .irq_done           (irq_done)
    );

endmodule
