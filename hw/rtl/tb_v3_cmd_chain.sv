// =============================================================================
// tb_v3_cmd_chain.sv — Pre-Synth Gate 4: End-to-End Micro-Instruction Chain TB
// Owned by @vivado-risk-critic (RT-DETRv2 V3.0 "RTD6" Bit-Exact Verification)
//
// Part A (Built-in Directed V3.0 Bit-Exact Suite, all via u_cmd_bram + 3x AXI4):
//   C1: PACK_RGB3 + u_din_lut (verifies trailing 13B forced 0 AFTER non-zero LUT)
//   C2: c_dense_packed=1 (conv1_1->conv1_2->8-px MaxPool3x3_s2 on-chip relay) +
//       Multi-Segment REG_PC_START/END Kick
//   C3: COP_VEC_RES_DUAL (sub_op=0 blk0 & sub_op=1 blk1, 8x PCOUT->PCIN Q8.7,
//       C48=0 unbiased dual-tap + 64b->128b i8 pack) -> chained 4-px AvgPool2x2_i16
//   C4: COP_VEC_LUT16 (8-BRAM36 Q8.7 LUT16_A+LUT16_B+64>>>7, relu=0 CSP & relu=1 S3)
//   C5: din_up2x=1 + dst_cb_off Concat + y_start=2 + 2D Strided CMD_DOUT
//   C6: WTGT_VALID_MASK (tok_base offset, zero after LUT) + CMD_DOUT argmax20_en=1
//       (ch20..31 ignored, ch18==ch9 tie-breaker -> cls 9, all-negative signed INT16)
//   C7: Full 4-Engine Concurrent Overlap (W || Din || Compute || Dout) speedup & exactness
//
// Part B (Real-Weight Gate 2 Golden Slice Replay, enabled via +REAL_SLICE_COUNT=K):
//   Replays K real-weight compiled V3Cmd256 slices exported by @quant-acc-auditor
//   in hw/rtl/sim_v3/ and checks 0-LSB Bit-Exact match against Gate 2 simulator!
// =============================================================================
`timescale 1ns / 1ps
`include "rtdetr_v3_isa.svh"

module tb_v3_cmd_chain;

    localparam logic [3:0] V3_WAIT_NONE = 4'b0000;

    // -------------------------------------------------------------------------
    // 1. Matched 250 MHz / 500 MHz Clocks & Resets
    // -------------------------------------------------------------------------
    logic aclk = 1'b0, clk_2x = 1'b0;
    logic aresetn = 1'b0, rst_2x_n = 1'b0;

    always begin
        #1.0; clk_2x = 1'b1; aclk = 1'b1;
        #1.0; clk_2x = 1'b0;
        #1.0; clk_2x = 1'b1; aclk = 1'b0;
        #1.0; clk_2x = 1'b0;
    end

    int cyc_now = 0;
    always_ff @(posedge aclk) begin
        if (!aresetn) cyc_now <= 0;
        else          cyc_now <= cyc_now + 1;
    end

    // -------------------------------------------------------------------------
    // 2. DUT Signals & Instantiation (rtdetr_accel_wrapper V3.0)
    // -------------------------------------------------------------------------
    logic [11:0]  s_axi_ctrl_awaddr  = 12'd0;
    logic         s_axi_ctrl_awvalid = 1'b0;
    logic         s_axi_ctrl_awready;
    logic [31:0]  s_axi_ctrl_wdata   = 32'd0;
    logic [3:0]   s_axi_ctrl_wstrb   = 4'hF;
    logic         s_axi_ctrl_wvalid  = 1'b0;
    logic         s_axi_ctrl_wready;
    logic [1:0]   s_axi_ctrl_bresp;
    logic         s_axi_ctrl_bvalid;
    logic         s_axi_ctrl_bready  = 1'b1;
    logic [11:0]  s_axi_ctrl_araddr  = 12'd0;
    logic         s_axi_ctrl_arvalid = 1'b0;
    logic         s_axi_ctrl_arready;
    logic [31:0]  s_axi_ctrl_rdata;
    logic [1:0]   s_axi_ctrl_rresp;
    logic         s_axi_ctrl_rvalid;
    logic         s_axi_ctrl_rready  = 1'b1;

    logic [0:0]   m_axi_wgt_arid;
    logic [39:0]  m_axi_wgt_araddr;
    logic [7:0]   m_axi_wgt_arlen;
    logic [2:0]   m_axi_wgt_arsize;
    logic [1:0]   m_axi_wgt_arburst;
    logic [3:0]   m_axi_wgt_arcache;
    logic [2:0]   m_axi_wgt_arprot;
    logic         m_axi_wgt_arvalid;
    logic         m_axi_wgt_arready;
    logic [0:0]   m_axi_wgt_rid;
    logic [127:0] m_axi_wgt_rdata;
    logic [1:0]   m_axi_wgt_rresp;
    logic         m_axi_wgt_rlast;
    logic         m_axi_wgt_rvalid;
    logic         m_axi_wgt_rready;

    logic [0:0]   m_axi_din_arid;
    logic [39:0]  m_axi_din_araddr;
    logic [7:0]   m_axi_din_arlen;
    logic [2:0]   m_axi_din_arsize;
    logic [1:0]   m_axi_din_arburst;
    logic [3:0]   m_axi_din_arcache;
    logic [2:0]   m_axi_din_arprot;
    logic         m_axi_din_arvalid;
    logic         m_axi_din_arready;
    logic [0:0]   m_axi_din_rid;
    logic [127:0] m_axi_din_rdata;
    logic [1:0]   m_axi_din_rresp;
    logic         m_axi_din_rlast;
    logic         m_axi_din_rvalid;
    logic         m_axi_din_rready;

    logic [0:0]   m_axi_dout_awid;
    logic [39:0]  m_axi_dout_awaddr;
    logic [7:0]   m_axi_dout_awlen;
    logic [2:0]   m_axi_dout_awsize;
    logic [1:0]   m_axi_dout_awburst;
    logic [3:0]   m_axi_dout_awcache;
    logic [2:0]   m_axi_dout_awprot;
    logic         m_axi_dout_awvalid;
    logic         m_axi_dout_awready;
    logic [127:0] m_axi_dout_wdata;
    logic [15:0]  m_axi_dout_wstrb;
    logic         m_axi_dout_wlast;
    logic         m_axi_dout_wvalid;
    logic         m_axi_dout_wready;
    logic [0:0]   m_axi_dout_bid;
    logic [1:0]   m_axi_dout_bresp;
    logic         m_axi_dout_bvalid;
    logic         m_axi_dout_bready;

    logic         irq_done;

    rtdetr_accel_wrapper #(
        .PP_PHYS (4)
    ) u_dut (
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
        .m_axi_wgt_arlock   (),
        .m_axi_wgt_arcache  (m_axi_wgt_arcache),
        .m_axi_wgt_arprot   (m_axi_wgt_arprot),
        .m_axi_wgt_arqos    (),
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
        .m_axi_din_arlock   (),
        .m_axi_din_arcache  (m_axi_din_arcache),
        .m_axi_din_arprot   (m_axi_din_arprot),
        .m_axi_din_arqos    (),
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
        .m_axi_dout_awlock  (),
        .m_axi_dout_awcache (m_axi_dout_awcache),
        .m_axi_dout_awprot  (m_axi_dout_awprot),
        .m_axi_dout_awqos   (),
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

    // -------------------------------------------------------------------------
    // 3. Large 4-Region 40-bit DDR Memory Model (16 MB total for Real Slices!)
    //    Region 0 (BASE0 = 0x8_0000_0000): 8 MB (524,288 beats) — Weights / LUTs
    //    Region 1 (BASE1 = 0x8_1000_0000): 4 MB (262,144 beats) — Input / Cmds
    //    Region 2 (BASE2 = 0x8_2000_0000): 2 MB (131,072 beats) — Transient Pool
    //    Region 3 (BASE3 = 0x0_3000_0000): 2 MB (131,072 beats) — Output Pool
    // -------------------------------------------------------------------------
    localparam logic [39:0] REG0_BASE  = 40'h8_0000_0000;
    localparam logic [39:0] REG1_BASE  = 40'h8_1000_0000;
    localparam logic [39:0] REG2_BASE  = 40'h8_2000_0000;
    localparam logic [39:0] REG3_BASE  = 40'h0_3000_0000;
    localparam int          R0_BEATS   = 524288; // 8 MB (fits full weights_hw_v2.bin slice!)
    localparam int          R1_BEATS   = 262144; // 4 MB
    localparam int          R2_BEATS   = 131072; // 2 MB
    localparam int          R3_BEATS   = 131072; // 2 MB

    logic [127:0] mem_r0 [0:R0_BEATS-1];
    logic [127:0] mem_r1 [0:R1_BEATS-1];
    logic [127:0] mem_r2 [0:R2_BEATS-1];
    logic [127:0] mem_r3 [0:R3_BEATS-1];
    logic [127:0] exp_buf [0:R3_BEATS-1]; // Expected golden output beats for Part B

    function automatic logic [127:0] ddr_read_beat(input logic [39:0] addr);
        logic [39:0] off;
        if (addr[3:0] != 4'd0) $fatal(1, "[G4 DDR] Unaligned READ 0x%010h", addr);
        if (addr >= REG0_BASE && addr < REG0_BASE + (40'(R0_BEATS) << 4)) begin
            off = (addr - REG0_BASE) >> 4; return mem_r0[off[18:0]];
        end else if (addr >= REG1_BASE && addr < REG1_BASE + (40'(R1_BEATS) << 4)) begin
            off = (addr - REG1_BASE) >> 4; return mem_r1[off[17:0]];
        end else if (addr >= REG2_BASE && addr < REG2_BASE + (40'(R2_BEATS) << 4)) begin
            off = (addr - REG2_BASE) >> 4; return mem_r2[off[16:0]];
        end else if (addr >= REG3_BASE && addr < REG3_BASE + (40'(R3_BEATS) << 4)) begin
            off = (addr - REG3_BASE) >> 4; return mem_r3[off[16:0]];
        end else begin
            $fatal(1, "[G4 DDR] Out-of-range READ 0x%010h", addr);
            return 128'd0;
        end
    endfunction

    task automatic ddr_write_beat(input logic [39:0] addr, input logic [127:0] data, input logic [15:0] strb);
        logic [39:0] off;
        logic [127:0] cur;
        if (addr[3:0] != 4'd0) $fatal(1, "[G4 DDR] Unaligned WRITE 0x%010h", addr);
        if (strb == 16'h0000) return;
        if (addr >= REG0_BASE && addr < REG0_BASE + (40'(R0_BEATS) << 4)) begin
            off = (addr - REG0_BASE) >> 4; cur = mem_r0[off[18:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r0[off[18:0]] = cur;
        end else if (addr >= REG1_BASE && addr < REG1_BASE + (40'(R1_BEATS) << 4)) begin
            off = (addr - REG1_BASE) >> 4; cur = mem_r1[off[17:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r1[off[17:0]] = cur;
        end else if (addr >= REG2_BASE && addr < REG2_BASE + (40'(R2_BEATS) << 4)) begin
            off = (addr - REG2_BASE) >> 4; cur = mem_r2[off[16:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r2[off[16:0]] = cur;
        end else if (addr >= REG3_BASE && addr < REG3_BASE + (40'(R3_BEATS) << 4)) begin
            off = (addr - REG3_BASE) >> 4; cur = mem_r3[off[16:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r3[off[16:0]] = cur;
        end else begin
            $fatal(1, "[G4 DDR] Out-of-range WRITE 0x%010h", addr);
        end
    endtask

    task automatic write_cmd(input logic [39:0] base_addr, input int idx, input logic [255:0] cmd);
        ddr_write_beat(base_addr + (idx * 32),      cmd[127:0],   16'hFFFF);
        ddr_write_beat(base_addr + (idx * 32) + 16, cmd[255:128], 16'hFFFF);
    endtask

    // -------------------------------------------------------------------------
    // 4. AXI4 Slave BFMs with Continuous Protocol Assertions & Backpressure
    // -------------------------------------------------------------------------
    int proto_err_cnt = 0;
    bit mild_stress   = 1'b1;
    logic [31:0] lfsr = 32'h1357_9BDF;
    always_ff @(posedge aclk) begin
        if (!aresetn) lfsr <= 32'h1357_9BDF;
        else          lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    end

    // HP0 WGT Read BFM + Checker
    logic [39:0] wgt_q_addr [0:31]; logic [7:0] wgt_q_len [0:31];
    int wgt_qh = 0, wgt_qt = 0, wgt_qc = 0, wgt_bi = 0;
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            wgt_qh <= 0; wgt_qt <= 0; wgt_qc <= 0; wgt_bi <= 0;
            m_axi_wgt_arready <= 1'b0; m_axi_wgt_rvalid <= 1'b0;
            m_axi_wgt_rdata <= 128'd0; m_axi_wgt_rlast <= 1'b0;
            m_axi_wgt_rresp <= 2'b00;  m_axi_wgt_rid <= 1'b0;
        end else begin
            automatic int qn = wgt_qc;
            if (m_axi_wgt_arvalid && m_axi_wgt_arready) begin
                if ((int'(m_axi_wgt_araddr[11:0]) + (int'(m_axi_wgt_arlen) + 1) * 16) > 4096 ||
                    m_axi_wgt_arlen > 8'd63 || m_axi_wgt_arsize !== 3'b100 || m_axi_wgt_araddr[3:0] !== 4'd0) begin
                    $display("[G4 AXI_ERR][HP0] addr=0x%010h len=%0d", m_axi_wgt_araddr, m_axi_wgt_arlen);
                    proto_err_cnt++;
                end
                wgt_q_addr[wgt_qt] <= m_axi_wgt_araddr;
                wgt_q_len[wgt_qt]  <= m_axi_wgt_arlen;
                wgt_qt             <= (wgt_qt + 1) & 31;
                qn++;
            end
            if (m_axi_wgt_rvalid && m_axi_wgt_rready) begin
                if (m_axi_wgt_rlast) begin
                    wgt_qh <= (wgt_qh + 1) & 31; wgt_bi <= 0; qn--;
                    m_axi_wgt_rvalid <= 1'b0;
                end else begin
                    wgt_bi <= wgt_bi + 1;
                    if (mild_stress && (lfsr[3:0] == 4'd0)) begin
                        m_axi_wgt_rvalid <= 1'b0;
                    end else begin
                        m_axi_wgt_rvalid <= 1'b1;
                        m_axi_wgt_rdata  <= ddr_read_beat(wgt_q_addr[wgt_qh] + ((wgt_bi + 1) * 16));
                        m_axi_wgt_rlast  <= ((wgt_bi + 1) == int'(wgt_q_len[wgt_qh]));
                    end
                end
            end else if (!m_axi_wgt_rvalid && (wgt_qc > 0)) begin
                m_axi_wgt_rvalid <= 1'b1;
                m_axi_wgt_rdata  <= ddr_read_beat(wgt_q_addr[wgt_qh] + (wgt_bi * 16));
                m_axi_wgt_rlast  <= (wgt_bi == int'(wgt_q_len[wgt_qh]));
            end
            wgt_qc <= qn;
            m_axi_wgt_arready <= (qn < 28) && (!mild_stress || (lfsr[6:4] != 3'd0));
        end
    end

    // HP1 DIN Read BFM + Checker
    logic [39:0] din_q_addr [0:31]; logic [7:0] din_q_len [0:31];
    int din_qh = 0, din_qt = 0, din_qc = 0, din_bi = 0;
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            din_qh <= 0; din_qt <= 0; din_qc <= 0; din_bi <= 0;
            m_axi_din_arready <= 1'b0; m_axi_din_rvalid <= 1'b0;
            m_axi_din_rdata <= 128'd0; m_axi_din_rlast <= 1'b0;
            m_axi_din_rresp <= 2'b00;  m_axi_din_rid <= 1'b0;
        end else begin
            automatic int qn = din_qc;
            if (m_axi_din_arvalid && m_axi_din_arready) begin
                if ((int'(m_axi_din_araddr[11:0]) + (int'(m_axi_din_arlen) + 1) * 16) > 4096 ||
                    m_axi_din_arlen > 8'd63 || m_axi_din_arsize !== 3'b100 || m_axi_din_araddr[3:0] !== 4'd0) begin
                    $display("[G4 AXI_ERR][HP1] addr=0x%010h len=%0d", m_axi_din_araddr, m_axi_din_arlen);
                    proto_err_cnt++;
                end
                din_q_addr[din_qt] <= m_axi_din_araddr;
                din_q_len[din_qt]  <= m_axi_din_arlen;
                din_qt             <= (din_qt + 1) & 31;
                qn++;
            end
            if (m_axi_din_rvalid && m_axi_din_rready) begin
                if (m_axi_din_rlast) begin
                    din_qh <= (din_qh + 1) & 31; din_bi <= 0; qn--;
                    m_axi_din_rvalid <= 1'b0;
                end else begin
                    din_bi <= din_bi + 1;
                    if (mild_stress && (lfsr[10:7] == 4'd0)) begin
                        m_axi_din_rvalid <= 1'b0;
                    end else begin
                        m_axi_din_rvalid <= 1'b1;
                        m_axi_din_rdata  <= ddr_read_beat(din_q_addr[din_qh] + ((din_bi + 1) * 16));
                        m_axi_din_rlast  <= ((din_bi + 1) == int'(din_q_len[din_qh]));
                    end
                end
            end else if (!m_axi_din_rvalid && (din_qc > 0)) begin
                m_axi_din_rvalid <= 1'b1;
                m_axi_din_rdata  <= ddr_read_beat(din_q_addr[din_qh] + (din_bi * 16));
                m_axi_din_rlast  <= (din_bi == int'(din_q_len[din_qh]));
            end
            din_qc <= qn;
            m_axi_din_arready <= (qn < 28) && (!mild_stress || (lfsr[13:11] != 3'd0));
        end
    end

    // HP2 DOUT Write BFM + Checker
    logic [39:0]  dout_aw_a [0:31]; logic [7:0] dout_aw_l [0:31];
    int dout_awh = 0, dout_awt = 0, dout_awc = 0;
    logic [127:0] dout_wd [0:255]; logic [15:0] dout_ws [0:255]; logic dout_wl [0:255];
    int dout_wh = 0, dout_wt = 0, dout_wc = 0, dout_wb = 0, dout_bp = 0;
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            dout_awh <= 0; dout_awt <= 0; dout_awc <= 0;
            dout_wh  <= 0; dout_wt  <= 0; dout_wc  <= 0; dout_wb <= 0; dout_bp <= 0;
            m_axi_dout_awready <= 1'b0; m_axi_dout_wready <= 1'b0;
            m_axi_dout_bvalid  <= 1'b0; m_axi_dout_bresp  <= 2'b00; m_axi_dout_bid <= 1'b0;
        end else begin
            automatic int awc = dout_awc;
            automatic int wc  = dout_wc;
            automatic int bp  = dout_bp;
            if (m_axi_dout_awvalid && m_axi_dout_awready) begin
                if ((int'(m_axi_dout_awaddr[11:0]) + (int'(m_axi_dout_awlen) + 1) * 16) > 4096 ||
                    m_axi_dout_awlen > 8'd63 || m_axi_dout_awsize !== 3'b100 || m_axi_dout_awaddr[3:0] !== 4'd0) begin
                    $display("[G4 AXI_ERR][HP2] addr=0x%010h len=%0d", m_axi_dout_awaddr, m_axi_dout_awlen);
                    proto_err_cnt++;
                end
                dout_aw_a[dout_awt] <= m_axi_dout_awaddr;
                dout_aw_l[dout_awt] <= m_axi_dout_awlen;
                dout_awt            <= (dout_awt + 1) & 31;
                awc++;
            end
            if (m_axi_dout_wvalid && m_axi_dout_wready) begin
                dout_wd[dout_wt] <= m_axi_dout_wdata;
                dout_ws[dout_wt] <= m_axi_dout_wstrb;
                dout_wl[dout_wt] <= m_axi_dout_wlast;
                dout_wt          <= (dout_wt + 1) & 255;
                wc++;
            end
            if (dout_awc > 0 && dout_wc > 0) begin
                automatic logic exp_l = (dout_wb == int'(dout_aw_l[dout_awh]));
                if (dout_wl[dout_wh] !== exp_l) begin
                    $display("[G4 AXI_ERR][HP2] WLAST mismatch wb=%0d awlen=%0d", dout_wb, dout_aw_l[dout_awh]);
                    proto_err_cnt++;
                end
                ddr_write_beat(dout_aw_a[dout_awh] + (dout_wb * 16), dout_wd[dout_wh], dout_ws[dout_wh]);
                dout_wh <= (dout_wh + 1) & 255; wc--;
                if (exp_l) begin
                    dout_awh <= (dout_awh + 1) & 31; awc--; dout_wb <= 0; bp++;
                end else begin
                    dout_wb <= dout_wb + 1;
                end
            end
            if (m_axi_dout_bvalid && m_axi_dout_bready) begin
                m_axi_dout_bvalid <= 1'b0;
            end else if (!m_axi_dout_bvalid && bp > 0 && (!mild_stress || (lfsr[15:14] != 2'd0))) begin
                m_axi_dout_bvalid <= 1'b1; m_axi_dout_bresp <= 2'b00; m_axi_dout_bid <= 1'b0;
                bp--;
            end
            dout_awc <= awc; dout_wc <= wc; dout_bp <= bp;
            m_axi_dout_awready <= (awc < 28) && (!mild_stress || (lfsr[18:16] != 3'd0));
            m_axi_dout_wready  <= (wc < 240) && (!mild_stress || (lfsr[21:19] != 3'd0));
        end
    end

    // -------------------------------------------------------------------------
    // 5. CSR & Command Builders (100% matching rtdetr_v3_isa.hpp / #50)
    // -------------------------------------------------------------------------
    task automatic csr_wr(input logic [5:0] reg_idx, input logic [31:0] val);
        bit aw_done = 0, w_done = 0; int g = 0;
        @(posedge aclk);
        s_axi_ctrl_awaddr <= {4'd0, reg_idx, 2'b00}; s_axi_ctrl_awvalid <= 1'b1;
        s_axi_ctrl_wdata  <= val; s_axi_ctrl_wstrb <= 4'hF; s_axi_ctrl_wvalid <= 1'b1;
        while (!(aw_done && w_done)) begin
            @(posedge aclk);
            if (!aw_done && s_axi_ctrl_awvalid && s_axi_ctrl_awready) begin aw_done = 1; s_axi_ctrl_awvalid <= 1'b0; end
            if (!w_done  && s_axi_ctrl_wvalid  && s_axi_ctrl_wready)  begin w_done  = 1; s_axi_ctrl_wvalid  <= 1'b0; end
            if (++g > 200) $fatal(1, "[G4 CSR_WR] TIMEOUT");
        end
        g = 0; while (!s_axi_ctrl_bvalid) begin @(posedge aclk); if (++g > 200) $fatal(1, "[G4 CSR_B] TIMEOUT"); end
    endtask

    task automatic csr_rd(input logic [5:0] reg_idx, output logic [31:0] val);
        int g = 0;
        @(posedge aclk);
        s_axi_ctrl_araddr <= {4'd0, reg_idx, 2'b00}; s_axi_ctrl_arvalid <= 1'b1;
        do begin @(posedge aclk); if (++g > 200) $fatal(1, "[G4 CSR_AR] TIMEOUT"); end while (!s_axi_ctrl_arready);
        s_axi_ctrl_arvalid <= 1'b0;
        g = 0; while (!s_axi_ctrl_rvalid) begin @(posedge aclk); if (++g > 200) $fatal(1, "[G4 CSR_R] TIMEOUT"); end
        val = s_axi_ctrl_rdata;
    endtask

    task automatic set_base(input int idx, input logic [39:0] phys);
        case (idx)
            0: begin csr_wr(CSR_BASE0_LO, phys[31:0]); csr_wr(CSR_BASE0_HI, {24'd0, phys[39:32]}); end
            1: begin csr_wr(CSR_BASE1_LO, phys[31:0]); csr_wr(CSR_BASE1_HI, {24'd0, phys[39:32]}); end
            2: begin csr_wr(CSR_BASE2_LO, phys[31:0]); csr_wr(CSR_BASE2_HI, {24'd0, phys[39:32]}); end
            3: begin csr_wr(CSR_BASE3_LO, phys[31:0]); csr_wr(CSR_BASE3_HI, {24'd0, phys[39:32]}); end
        endcase
    endtask

    task automatic load_cmd_bram(input logic [39:0] phys, input int count);
        logic [31:0] st; int p = 0;
        csr_wr(CSR_CMD_LOAD_ADDR_LO, phys[31:0]);
        csr_wr(CSR_CMD_LOAD_ADDR_HI, {3'd0, count[12:0], 8'd0, phys[39:32]});
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CMD_LOAD_START));
        do begin
            csr_rd(CSR_STATUS, st);
            if (++p > 50000) $fatal(1, "[G4 CMD_LOAD] TIMEOUT st=0x%08h", st);
        end while (!st[STAT_BIT_CMD_LOAD_DONE]);
    endtask

    task automatic run_segment(input int pc_start, input int pc_end, input string tag);
        logic [31:0] st; int p = 0;
        csr_wr(CSR_CMD_PC_RANGE, {4'd0, pc_end[11:0], 4'd0, pc_start[11:0]});
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CMD_START) | (32'd1 << CTRL_BIT_IRQ_EN));
        do begin
            csr_rd(CSR_STATUS, st);
            if (++p > 200000) $fatal(1, "[%s] TIMEOUT waiting CMD_DONE st=0x%08h", tag, st);
        end while (!st[STAT_BIT_CMD_DONE]);
        if (st[STAT_BIT_ERR_URAM_CONF] || st[STAT_BIT_ERR_WDOG] || st[STAT_BIT_ERR_AXI_RESP])
            $fatal(1, "[%s] ERROR FLAGS SET: st=0x%08h", tag, st);
    endtask

    function automatic logic [255:0] mk_barrier(input logic [3:0] wm, input logic end_seg);
        logic [255:0] c = '0;
        c[31:0] = {24'd0, end_seg, wm, V3_OP_NOP_BARRIER};
        return c;
    endfunction

    function automatic logic [255:0] mk_load_w(
        input logic [3:0] wm, input logic [1:0] bsel, input logic [1:0] n_subs,
        input logic [3:0] t0, input logic [23:0] o0, input logic [15:0] l0, input logic [11:0] d0,
        input logic [3:0] t1 = 4'd0, input logic [23:0] o1 = 24'd0, input logic [15:0] l1 = 16'd0, input logic [11:0] d1 = 12'd0,
        input logic [3:0] t2 = 4'd0, input logic [23:0] o2 = 24'd0, input logic [15:0] l2 = 16'd0, input logic [11:0] d2 = 12'd0
    );
        logic [255:0] c = '0;
        logic [1:0] n_enc = (n_subs > 0) ? (n_subs - 2'd1) : 2'd0;
        c[31:0]    = {8'd0, t2, t1, t0, n_enc, bsel, 1'b0, wm, V3_OP_LOAD_W};
        c[63:32]   = {l0[7:0], o0};
        c[95:64]   = {o1, l0[15:8]};
        c[127:96]  = {l2, l1};
        c[159:128] = {8'd0, o2};
        c[191:160] = {8'd0, d1, d0};
        c[223:192] = {20'd0, d2};
        return c;
    endfunction

    function automatic logic [255:0] mk_din(
        input logic [3:0]  wm, input logic [1:0] bsel, input logic [27:0] boff,
        input logic        dpool, input logic [1:0] pmode, input logic lut_en, input logic up2x, input logic vmask_en,
        input logic [15:0] srb, input logic [15:0] drsb,
        input logic [11:0] dbase, input logic [10:0] wpx, input logic [7:0] cblks,
        input logic [10:0] drs, input logic [7:0] dcblks, input logic [7:0] dcboff,
        input logic [11:0] nrows, input logic [11:0] ystart = 12'd0, input logic [13:0] tokbase = 14'd0
    );
        logic [255:0] c = '0;
        c[31:0]    = {16'd0, vmask_en, up2x, lut_en, pmode, dpool, bsel, 1'b0, wm, V3_OP_DIN};
        c[63:32]   = {4'd0, boff};
        c[95:64]   = {srb, drsb};
        c[127:96]  = {1'b0, cblks, wpx, dbase};
        c[159:128] = {5'd0, dcboff, dcblks, drs};
        c[191:160] = {8'd0, ystart, nrows};
        c[223:192] = {18'd0, tokbase};
        return c;
    endfunction

    function automatic logic [255:0] mk_dout(
        input logic [3:0]  wm, input logic [1:0] bsel, input logic [27:0] boff,
        input logic        spool, input logic argmax20,
        input logic [15:0] drb, input logic [15:0] drsb,
        input logic [11:0] sbase, input logic [10:0] wpx, input logic [7:0] cblks,
        input logic [10:0] srs, input logic [11:0] nrows, input logic [19:0] tbeats, input logic [11:0] ystart = 12'd0
    );
        logic [255:0] c = '0;
        c[31:0]    = {20'd0, argmax20, spool, bsel, 1'b0, wm, V3_OP_DOUT};
        c[63:32]   = {4'd0, boff};
        c[95:64]   = {drb, drsb};
        c[127:96]  = {1'b0, cblks, wpx, sbase};
        c[159:128] = {21'd0, srs};
        c[191:160] = {8'd0, ystart, nrows};
        c[223:192] = {12'd0, tbeats};
        return c;
    endfunction

    function automatic logic [255:0] mk_compute(
        input logic [3:0]  wm, input logic [2:0] cop, input logic [1:0] actm, input logic out_i16,
        input logic        spool, input logic dpool, input logic wbank,
        input logic        subop, input logic s2, input logic pad, input logic [1:0] khm, input logic pad_ydis,
        input logic        dpack, input logic vrelu, input logic [11:0] sb_base, input logic wr_i16, input logic wr_i8,
        input logic [11:0] oh, input logic [11:0] ow, input logic [11:0] ih, input logic [11:0] iw, input logic [7:0] icb,
        input logic [11:0] sbase, input logic [11:0] dbase, input logic [9:0] pbase,
        input logic [15:0] ma, input logic [15:0] mb, input logic [4:0] sh, input logic [10:0] srs,
        input logic [10:0] drs, input logic [7:0] dcblks, input logic [7:0] dcboff, input logic [11:0] dbase_i8 = 12'd0
    );
        logic [255:0] c = '0;
        c[31:0]    = {5'd0, wr_i8, wr_i16, sb_base, vrelu, dpack, 4'd0, wm, V3_OP_COMPUTE};
        c[63:32]   = {16'd0, pad_ydis, 1'b0, khm, pad, s2, subop, wbank, dpool, spool, out_i16, actm, cop};
        c[95:64]   = {8'hFF, ow, oh};
        c[127:96]  = {icb, iw, ih};
        c[159:128] = {8'd0, dbase, sbase};
        c[191:160] = {6'd0, ma, pbase};
        c[223:192] = {srs, sh, mb};
        if (cop == V3_COP_VEC_RES_DUAL)
            c[255:224] = {8'd0, dbase_i8, 1'b0, drs};
        else
            c[255:224] = {5'd0, dcboff, dcblks, drs};
        return c;
    endfunction

    function automatic logic signed [7:0] clamp_i8(input longint v, input bit relu);
        longint x = v;
        if (x > 127) x = 127;
        else if (x < -127) x = -127;
        if (relu && x < 0) x = 0;
        return x[7:0];
    endfunction

    function automatic logic signed [15:0] clamp_i16(input longint v, input bit relu);
        longint x = v;
        if (x > 32767) x = 32767;
        else if (x < -32767) x = -32767;
        if (relu && x < 0) x = 0;
        return x[15:0];
    endfunction

    // Shared scratch arrays for golden models
    logic signed [7:0]  g_in   [4][16][32];
    logic signed [7:0]  g_in2  [4][16][32];
    logic signed [7:0]  g_c12  [4][16][32];
    logic signed [7:0]  g_mp   [2][8][32];
    logic signed [15:0] g_r0_16[4][16][32];
    logic signed [7:0]  g_r0_8 [4][16][32];
    logic signed [15:0] g_r1_16[4][16][32];
    logic signed [7:0]  g_r1_8 [4][16][32];
    logic signed [7:0]  g_avg  [2][8][32];
    logic signed [15:0] g_lutA [0:255];
    logic signed [15:0] g_lutB [0:255];
    logic signed [7:0]  g_dlut [0:255];

    // -------------------------------------------------------------------------
    // 6. Main Gate 4 Verification Program (Part A Directed + Part B Real Slices)
    // -------------------------------------------------------------------------
    initial begin : main_gate4
        automatic int real_slice_count = 0;
        automatic int skip_directed    = 0;
        automatic int slice_start      = 0;
        automatic int slice_end        = -1;
        int pa_rc;
        logic [31:0] rd_val;
        int errs;

        pa_rc = $value$plusargs("REAL_SLICE_COUNT=%d", real_slice_count);
        pa_rc = $value$plusargs("SKIP_DIRECTED=%d", skip_directed);
        pa_rc = $value$plusargs("SLICE_START=%d", slice_start);
        pa_rc = $value$plusargs("SLICE_END=%d", slice_end);
        if (slice_end < 0) slice_end = real_slice_count - 1;

        repeat (8) @(posedge aclk);
        aresetn <= 1'b1; rst_2x_n <= 1'b1;
        repeat (8) @(posedge aclk);

        csr_rd(CSR_IP_ID, rd_val);
        if (rd_val !== V3_IP_ID_VAL)
            $fatal(1, "[G4] BAD IP_ID=0x%08h (exp 0x%08h)", rd_val, V3_IP_ID_VAL);

        set_base(0, REG0_BASE);
        set_base(1, REG1_BASE);
        set_base(2, REG2_BASE);
        set_base(3, REG3_BASE);

        if (!skip_directed) begin
            // =================================================================
            // C1: PACK_RGB3 + u_din_lut (Trailing 13B MUST stay 0 AFTER LUT!)
            // =================================================================
            // Build non-trivial LUT where BOTH entry 0 and entry 128 are NON-ZERO (0x55)!
            for (int i = 0; i < 256; i++) begin
                automatic int s = (i - 128);
                automatic int mapped = (s == 0) ? 85 : ((s > 60) ? 60 : ((s < -60) ? -60 : (s + 5)));
                g_dlut[i] = mapped[7:0];
            end
            // Write LUT (16 beats = 256B) to REG0 + 0x0000
            for (int b = 0; b < 16; b++) begin
                automatic logic [127:0] w = 128'd0;
                for (int k = 0; k < 16; k++) w[8*k +: 8] = g_dlut[b*16 + k];
                ddr_write_beat(REG0_BASE + (b * 16), w, 16'hFFFF);
            end
            // Write 2 rows x 16 px x 3B = 96B = 6 beats to REG1 + 0x0000
            begin
                logic [7:0] rgb_bytes [0:95];
                for (int y = 0; y < 2; y++)
                    for (int x = 0; x < 16; x++) begin
                        rgb_bytes[(y*16 + x)*3 + 0] = 8'((y*37 + x*7 - 50) & 255);
                        rgb_bytes[(y*16 + x)*3 + 1] = 8'((x == 3) ? 0 : ((y*19 - x*11 + 20) & 255));
                        rgb_bytes[(y*16 + x)*3 + 2] = 8'((y*53 + x*13 + 90) & 255);
                    end
                for (int b = 0; b < 6; b++) begin
                    automatic logic [127:0] w = 128'd0;
                    for (int k = 0; k < 16; k++) w[8*k +: 8] = rgb_bytes[b*16 + k];
                    ddr_write_beat(REG1_BASE + (b * 16), w, 16'hFFFF);
                end
                write_cmd(REG1_BASE + 40'h1000, 0,
                    mk_load_w(V3_WAIT_ALL, 2'd0, 2'd1, V3_WTGT_DIN_LUT, 24'd0, 16'd16, 12'd0));
                write_cmd(REG1_BASE + 40'h1000, 1,
                    mk_din(V3_WAIT_W, 2'd1, 28'd0, 1'b0, V3_PACK_RGB3, 1'b1, 1'b0, 1'b0,
                           16'd3, 16'd3, 12'd0, 11'd16, 8'd1, 11'd2, 8'd1, 8'd0, 12'd2));
                write_cmd(REG1_BASE + 40'h1000, 2,
                    mk_dout(V3_WAIT_DIN, 2'd3, 28'd0, 1'b0, 1'b0,
                            16'd16, 16'd16, 12'd0, 11'd16, 8'd1, 11'd2, 12'd2, 20'd32));
                write_cmd(REG1_BASE + 40'h1000, 3, mk_barrier(V3_WAIT_ALL, 1'b1));
                load_cmd_bram(REG1_BASE + 40'h1000, 4);
                run_segment(0, 3, "G4-C1-RGB3");

                errs = 0;
                for (int px = 0; px < 32; px++) begin
                    automatic logic [127:0] got = ddr_read_beat(REG3_BASE + (px * 16));
                    for (int ch = 0; ch < 16; ch++) begin
                        logic [7:0] exp_b;
                        if (ch < 3) begin
                            automatic logic [7:0] raw_b = rgb_bytes[px*3 + ch];
                            exp_b = g_dlut[raw_b ^ 8'h80];
                        end else begin
                            exp_b = 8'd0; // MUST BE 0 AFTER LUT!
                        end
                        if (got[8*ch +: 8] !== exp_b) begin
                            if (errs < 8) $display("[C1 MISMATCH] px=%0d ch=%0d got=0x%02h exp=0x%02h", px, ch, got[8*ch +: 8], exp_b);
                            errs++;
                        end
                    end
                end
                if (errs != 0) $fatal(1, "[G4-C1] FAILED with %0d byte errs!", errs);
                $display("[PASS] G4-C1: PACK_RGB3 + u_din_lut + post-LUT trailing-13B zeroing (512/512 B 0-LSB EXACT)");
            end

            // =================================================================
            // C2: c_dense_packed=1 (Dense 3x3 s1 p1 IC=32->OC=32) +
            //     8-px MaxPool3x3_s2 On-Chip Relay + Multi-Segment Kick!
            // =================================================================
            // Input: H=4, W=16, IC=32 (packed 2 beats/px -> 128 beats) at REG1+0x2000
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 16; x++)
                    for (int c = 0; c < 32; c++)
                        g_in[y][x][c] = 8'(((y*7 + x*3 + c*5) % 15) - 7);
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 16; x++)
                    for (int cb = 0; cb < 2; cb++) begin
                        automatic logic [127:0] w = 128'd0;
                        for (int k = 0; k < 16; k++) w[8*k +: 8] = g_in[y][x][cb*16 + k];
                        ddr_write_beat(REG1_BASE + 40'h2000 + ((y*16 + x)*2 + cb)*16, w, 16'hFFFF);
                    end

            // Dense W8 weights: 9 taps x 4 ic_blks = 36 rows -> 36*8 = 288 beats each for WBUF0(w_lo) & WBUF1(w_hi)
            // Use distinct w0 = +2 for even tap, +1 for odd; w1 = -1 -> exercises every ic_blk & tap!
            for (int row = 0; row < 36; row++) begin
                automatic int ktap = row / 4;
                automatic int icb  = row % 4;
                automatic logic signed [7:0] w0 = (ktap % 2 == 0) ? 8'sd2 : 8'sd1;
                automatic logic signed [7:0] w1 = (icb  % 2 == 0) ? -8'sd1 : 8'sd1;
                for (int sub = 0; sub < 8; sub++) begin
                    ddr_write_beat(REG0_BASE + 40'h1000 + (row*8 + sub)*16, {16{w0}}, 16'hFFFF);
                    ddr_write_beat(REG0_BASE + 40'h4000 + (row*8 + sub)*16, {16{w1}}, 16'hFFFF);
                end
            end
            // Params: 32 beats at REG0+0x7000 (M=1024, sh=10, bias = oc - 12)
            for (int oc = 0; oc < 32; oc++) begin
                automatic logic signed [47:0] c48 = ($signed(oc - 12)) * 48'sd1024 + 48'sd512;
                automatic logic [127:0] pw = {43'd0, 5'd10, 16'd1024, 16'd0, c48};
                ddr_write_beat(REG0_BASE + 40'h7000 + oc*16, pw, 16'hFFFF);
            end

            // Golden Dense 3x3 s1 p1 + ReLU + 8-px MaxPool3x3_s2
            for (int oy = 0; oy < 4; oy++)
                for (int ox = 0; ox < 16; ox++)
                    for (int oc = 0; oc < 32; oc++) begin
                        automatic longint acc = 0;
                        for (int kh = 0; kh < 3; kh++)
                            for (int kw = 0; kw < 3; kw++) begin
                                automatic int iy = oy + kh - 1;
                                automatic int ix = ox + kw - 1;
                                if (iy >= 0 && iy < 4 && ix >= 0 && ix < 16) begin
                                    automatic int ktap = kh*3 + kw;
                                    automatic int w0 = (ktap % 2 == 0) ? 2 : 1;
                                    for (int icb = 0; icb < 4; icb++) begin
                                        automatic int w1 = (icb % 2 == 0) ? -1 : 1;
                                        for (int g = 0; g < 4; g++) begin
                                            acc += longint'(g_in[iy][ix][icb*8 + g*2 + 0]) * w0
                                                 + longint'(g_in[iy][ix][icb*8 + g*2 + 1]) * w1;
                                        end
                                    end
                                end
                            end
                        g_c12[oy][ox][oc] = clamp_i8(acc + (oc - 12), 1'b1);
                    end

            for (int oy = 0; oy < 2; oy++)
                for (int ox = 0; ox < 8; ox++)
                    for (int oc = 0; oc < 32; oc++) begin
                        automatic logic signed [7:0] mv = -8'sd128;
                        for (int kh = 0; kh < 3; kh++)
                            for (int kw = 0; kw < 3; kw++) begin
                                automatic int iy = oy*2 + kh - 1;
                                automatic int ix = ox*2 + kw - 1;
                                automatic logic signed [7:0] v = (iy >= 0 && iy < 4 && ix >= 0 && ix < 16) ? g_c12[iy][ix][oc] : -8'sd128;
                                if (v > mv) mv = v;
                            end
                        g_mp[oy][ox][oc] = mv;
                    end

            // Multi-Segment Program at REG1+0x3000:
            //   Seg 1 (PC 0..3): Load W0/W1/Param + Din(Pool0) + Dense3x3(c_dense_packed=1, Pool0->Pool1) + Barrier
            //   Seg 2 (PC 4..6): 8-px MaxPool3x3_s2(Pool1->Pool0) + Dout(Pool0->REG3+0x1000) + Barrier
            write_cmd(REG1_BASE + 40'h3000, 0,
                mk_load_w(V3_WAIT_ALL, 2'd0, 2'd3,
                          V3_WTGT_WBUF0, 24'h100, 16'd288, 12'd0,
                          V3_WTGT_WBUF1, 24'h400, 16'd288, 12'd0,
                          V3_WTGT_PARAM, 24'h700, 16'd32,  12'd0));
            write_cmd(REG1_BASE + 40'h3000, 1,
                mk_din(V3_WAIT_NONE, 2'd1, 28'h200, 1'b0, V3_PACK_RAW, 1'b0, 1'b0, 1'b0,
                       16'd32, 16'd32, 12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd4));
            write_cmd(REG1_BASE + 40'h3000, 2,
                mk_compute(V3_WAIT_W | V3_WAIT_DIN, V3_COP_PE_DENSE, 2'd1, 1'b0,
                           1'b0, 1'b1, 1'b0, 1'b0, 1'b0, 1'b1, 2'd1, 1'b0,
                           1'b1 /*dense_packed!*/, 1'b0, 12'd0, 1'b0, 1'b0,
                           12'd4, 12'd16, 12'd4, 12'd16, 8'd4 /*IC/8=4*/,
                           12'd0, 12'd0, 10'd0, 16'd0, 16'd0, 5'd0, 11'd2,
                           11'd2, 8'd2, 8'd0));
            write_cmd(REG1_BASE + 40'h3000, 3, mk_barrier(V3_WAIT_ALL, 1'b1));
            write_cmd(REG1_BASE + 40'h3000, 4,
                mk_compute(V3_WAIT_ALL, V3_COP_VEC_MAXPOOL, 2'd0, 1'b0,
                           1'b1, 1'b0, 1'b0, 1'b0, 1'b1, 1'b1, 2'd1, 1'b0,
                           1'b0, 1'b0, 12'd0, 1'b0, 1'b0,
                           12'd2, 12'd8, 12'd4, 12'd16, 8'd2,
                           12'd0, 12'd0, 10'd0, 16'd0, 16'd0, 5'd0, 11'd2,
                           11'd2, 8'd2, 8'd0));
            write_cmd(REG1_BASE + 40'h3000, 5,
                mk_dout(V3_WAIT_C, 2'd3, 28'h100, 1'b0, 1'b0,
                        16'd16, 16'd16, 12'd0, 11'd8, 8'd2, 11'd2, 12'd2, 20'd32));
            write_cmd(REG1_BASE + 40'h3000, 6, mk_barrier(V3_WAIT_ALL, 1'b1));

            load_cmd_bram(REG1_BASE + 40'h3000, 7);
            run_segment(0, 3, "G4-C2-SEG1-DENSE_PACKED");
            run_segment(4, 6, "G4-C2-SEG2-MAXPOOL8PX");

            errs = 0;
            for (int y = 0; y < 2; y++)
                for (int x = 0; x < 8; x++)
                    for (int cb = 0; cb < 2; cb++) begin
                        automatic logic [127:0] got = ddr_read_beat(REG3_BASE + 40'h1000 + ((y*8 + x)*2 + cb)*16);
                        for (int k = 0; k < 16; k++) begin
                            automatic logic signed [7:0] gb = $signed(got[8*k +: 8]);
                            if (gb !== g_mp[y][x][cb*16 + k]) begin
                                if (errs < 8) $display("[C2 MISMATCH] y=%0d x=%0d c=%0d got=%0d exp=%0d", y, x, cb*16+k, gb, g_mp[y][x][cb*16+k]);
                                errs++;
                            end
                        end
                    end
            if (errs != 0) $fatal(1, "[G4-C2] FAILED with %0d mismatches!", errs);
            $display("[PASS] G4-C2: c_dense_packed=1 + 8-px MaxPool3x3_s2 + Multi-Segment Kick (512/512 B 0-LSB EXACT)");

            // =================================================================
            // C3: COP_VEC_RES_DUAL (sub_op=0 blk0 + sub_op=1 blk1, 8x PCOUT->PCIN
            //     C48=0 Unbiased Dual-Tap + 64b->128b i8 pack) -> 4-px AvgPool2x2_i16!
            // =================================================================
            // Load A (g_in -> Pool0 base 0) and B (g_in2 -> Pool1 base 16)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 16; x++)
                    for (int c = 0; c < 32; c++)
                        g_in2[y][x][c] = 8'(((y*13 - x*5 + c*11) % 201) - 100);
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 16; x++)
                    for (int cb = 0; cb < 2; cb++) begin
                        automatic logic [127:0] w = 128'd0;
                        for (int k = 0; k < 16; k++) w[8*k +: 8] = g_in2[y][x][cb*16 + k];
                        ddr_write_beat(REG1_BASE + 40'h4000 + ((y*16 + x)*2 + cb)*16, w, 16'hFFFF);
                    end

            // Golden blk0 (sub_op=0, M_a=513, M_b=769, sh=10, relu=1)
            // Golden blk1 (sub_op=1, A=g_in2, B=g_r0_16, M_a=641, M_b=387, sh=10, relu=1)
            // Golden AvgPool2x2_i16 (res_m_a=1613, res_sh=19 -> ~1.575x / 4 * 1/128, relu=0)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 16; x++)
                    for (int c = 0; c < 32; c++) begin
                        automatic longint p0 = (longint'(g_in[y][x][c]) <<< 7) * 513 + (longint'(g_in2[y][x][c]) <<< 7) * 769;
                        longint p1;
                        g_r0_16[y][x][c] = clamp_i16((p0 + (64'sd1 <<< 9))  >>> 10, 1'b1);
                        g_r0_8 [y][x][c] = clamp_i8 ((p0 + (64'sd1 <<< 16)) >>> 17, 1'b1);
                        p1 = (longint'(g_in2[y][x][c]) <<< 7) * 641 + longint'(g_r0_16[y][x][c]) * 387;
                        g_r1_16[y][x][c] = clamp_i16((p1 + (64'sd1 <<< 9))  >>> 10, 1'b1);
                        g_r1_8 [y][x][c] = clamp_i8 ((p1 + (64'sd1 <<< 16)) >>> 17, 1'b1);
                    end
            for (int oy = 0; oy < 2; oy++)
                for (int ox = 0; ox < 8; ox++)
                    for (int c = 0; c < 32; c++) begin
                        automatic longint s18 = longint'(g_r1_16[oy*2][ox*2][c]) + longint'(g_r1_16[oy*2][ox*2+1][c])
                                              + longint'(g_r1_16[oy*2+1][ox*2][c]) + longint'(g_r1_16[oy*2+1][ox*2+1][c]);
                        g_avg[oy][ox][c] = clamp_i8((s18 * 1613 + (64'sd1 <<< 18)) >>> 19, 1'b0);
                    end

            write_cmd(REG1_BASE + 40'h5000, 0,
                mk_din(V3_WAIT_ALL, 2'd1, 28'h200, 1'b0, V3_PACK_RAW, 1'b0, 1'b0, 1'b0,
                       16'd32, 16'd32, 12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd4));
            write_cmd(REG1_BASE + 40'h5000, 1,
                mk_din(V3_WAIT_DIN, 2'd1, 28'h400, 1'b1, V3_PACK_RAW, 1'b0, 1'b0, 1'b0,
                       16'd32, 16'd32, 12'd16, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd4));
            // blk0: A=Pool0[0], B=Pool1[16] -> Pool0[64] (i16, rstride=4) & Pool1[64] (i8, rstride=2)
            write_cmd(REG1_BASE + 40'h5000, 2,
                mk_compute(V3_WAIT_DIN, V3_COP_VEC_RES_DUAL, 2'd0, 1'b0,
                           1'b0 /*spool*/, 1'b0 /*dpool*/, 1'b0, 1'b0 /*subop=0 i8+i8*/, 1'b0, 1'b0, 2'd0, 1'b0,
                           1'b0, 1'b1 /*vrelu*/, 12'd16 /*src_b*/, 1'b1 /*wr_i16*/, 1'b1 /*wr_i8*/,
                           12'd4, 12'd16, 12'd4, 12'd16, 8'd2 /*C/16*/,
                           12'd0, 12'd64, 10'd0, 16'd513, 16'd769, 5'd10, 11'd2,
                           11'd4 /*i16 drs*/, 8'd0, 8'd0, 12'd64 /*dst_base_i8*/));
            // blk1: A=Pool1[16] (spool=1), B=Pool0[64] (spool^1=0) -> Pool0[128] (i16) & Pool1[160] (i8)
            write_cmd(REG1_BASE + 40'h5000, 3,
                mk_compute(V3_WAIT_C, V3_COP_VEC_RES_DUAL, 2'd0, 1'b0,
                           1'b1 /*spool*/, 1'b0 /*dpool*/, 1'b0, 1'b1 /*subop=1 i8+i16*/, 1'b0, 1'b0, 2'd0, 1'b0,
                           1'b0, 1'b1 /*vrelu*/, 12'd64 /*src_b*/, 1'b1 /*wr_i16*/, 1'b1 /*wr_i8*/,
                           12'd4, 12'd16, 12'd4, 12'd16, 8'd2,
                           12'd16, 12'd128, 10'd0, 16'd641, 16'd387, 5'd10, 11'd2,
                           11'd4, 8'd0, 8'd0, 12'd160));
            // Chained 4-px AvgPool2x2_i16: Pool0[128] (i16, rstride=4) -> Pool1[200] (i8, rstride=2)
            write_cmd(REG1_BASE + 40'h5000, 4,
                mk_compute(V3_WAIT_C, V3_COP_VEC_AVG_I16, 2'd0, 1'b0,
                           1'b0, 1'b1, 1'b0, 1'b0, 1'b1, 1'b0, 2'd0, 1'b0,
                           1'b0, 1'b0 /*vrelu*/, 12'd0, 1'b0, 1'b0,
                           12'd2, 12'd8, 12'd4, 12'd16, 8'd2 /*C/16*/,
                           12'd128, 12'd200, 10'd0, 16'd1613, 16'd0, 5'd19, 11'd4 /*i16 srs*/,
                           11'd2, 8'd2, 8'd0));
            // Dump res0_i16 (256 beats), out0_i8 (128 beats), out1_i8 (128 beats), avg_i8 (32 beats)
            write_cmd(REG1_BASE + 40'h5000, 5,
                mk_dout(V3_WAIT_C, 2'd3, 28'h200, 1'b0, 1'b0, 16'd64, 16'd64, 12'd64,  11'd16, 8'd4, 11'd4, 12'd4, 20'd256));
            write_cmd(REG1_BASE + 40'h5000, 6,
                mk_dout(V3_WAIT_DOUT, 2'd3, 28'h300, 1'b1, 1'b0, 16'd32, 16'd32, 12'd64,  11'd16, 8'd2, 11'd2, 12'd4, 20'd128));
            write_cmd(REG1_BASE + 40'h5000, 7,
                mk_dout(V3_WAIT_DOUT, 2'd3, 28'h400, 1'b1, 1'b0, 16'd32, 16'd32, 12'd160, 11'd16, 8'd2, 11'd2, 12'd4, 20'd128));
            write_cmd(REG1_BASE + 40'h5000, 8,
                mk_dout(V3_WAIT_DOUT, 2'd3, 28'h500, 1'b1, 1'b0, 16'd16, 16'd16, 12'd200, 11'd8,  8'd2, 11'd2, 12'd2, 20'd32));
            write_cmd(REG1_BASE + 40'h5000, 9, mk_barrier(V3_WAIT_ALL, 1'b1));

            load_cmd_bram(REG1_BASE + 40'h5000, 10);
            run_segment(0, 9, "G4-C3-RES_DUAL_AVG16");

            errs = 0;
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 16; x++) begin
                    for (int cb = 0; cb < 4; cb++) begin
                        automatic logic [127:0] got16 = ddr_read_beat(REG3_BASE + 40'h2000 + ((y*16 + x)*4 + cb)*16);
                        for (int k = 0; k < 8; k++) begin
                            automatic logic signed [15:0] gv = $signed(got16[16*k +: 16]);
                            if (gv !== g_r0_16[y][x][cb*8 + k]) begin
                                if (errs < 8) $display("[C3-r0_i16 MISMATCH] y=%0d x=%0d c=%0d got=%0d exp=%0d", y, x, cb*8+k, gv, g_r0_16[y][x][cb*8+k]);
                                errs++;
                            end
                        end
                    end
                    for (int cb = 0; cb < 2; cb++) begin
                        automatic logic [127:0] g0 = ddr_read_beat(REG3_BASE + 40'h3000 + ((y*16 + x)*2 + cb)*16);
                        automatic logic [127:0] g1 = ddr_read_beat(REG3_BASE + 40'h4000 + ((y*16 + x)*2 + cb)*16);
                        for (int k = 0; k < 16; k++) begin
                            if ($signed(g0[8*k +: 8]) !== g_r0_8[y][x][cb*16 + k]) begin
                                if (errs < 8) $display("[C3-r0_i8 MISMATCH] y=%0d x=%0d c=%0d got=%0d exp=%0d", y, x, cb*16+k, $signed(g0[8*k +: 8]), g_r0_8[y][x][cb*16+k]);
                                errs++;
                            end
                            if ($signed(g1[8*k +: 8]) !== g_r1_8[y][x][cb*16 + k]) begin
                                if (errs < 8) $display("[C3-r1_i8 MISMATCH] y=%0d x=%0d c=%0d got=%0d exp=%0d", y, x, cb*16+k, $signed(g1[8*k +: 8]), g_r1_8[y][x][cb*16+k]);
                                errs++;
                            end
                        end
                    end
                end
            for (int y = 0; y < 2; y++)
                for (int x = 0; x < 8; x++)
                    for (int cb = 0; cb < 2; cb++) begin
                        automatic logic [127:0] ga = ddr_read_beat(REG3_BASE + 40'h5000 + ((y*8 + x)*2 + cb)*16);
                        for (int k = 0; k < 16; k++) begin
                            if ($signed(ga[8*k +: 8]) !== g_avg[y][x][cb*16 + k]) begin
                                if (errs < 8) $display("[C3-avg_i16 MISMATCH] y=%0d x=%0d c=%0d got=%0d exp=%0d", y, x, cb*16+k, $signed(ga[8*k +: 8]), g_avg[y][x][cb*16+k]);
                                errs++;
                            end
                        end
                    end
            if (errs != 0) $fatal(1, "[G4-C3] FAILED with %0d mismatches!", errs);
            $display("[PASS] G4-C3: 8-pair PCOUT->PCIN Q8.7 Unbiased Dual-Tap (blk0+blk1, 64b->128b) + Chained 4-px AvgPool2x2_i16 (0-LSB EXACT!)");

            // =================================================================
            // C4: COP_VEC_LUT16 (8-BRAM36 Q8.7, relu=0 CCFM CSP & relu=1 S3!)
            // =================================================================
            for (int i = 0; i < 256; i++) begin
                automatic int q = i - 128;
                g_lutA[i] = 16'((q * 163) - 120);   // range ~[-20984, +20581]
                g_lutB[i] = 16'((q * 97)  + 64);    // asymmetric signed Q8.7
            end
            for (int b = 0; b < 32; b++) begin
                automatic logic [127:0] wa = 128'd0;
                automatic logic [127:0] wb = 128'd0;
                for (int k = 0; k < 8; k++) begin
                    wa[16*k +: 16] = g_lutA[b*8 + k];
                    wb[16*k +: 16] = g_lutB[b*8 + k];
                end
                ddr_write_beat(REG0_BASE + 40'h8000 + b*16, wa, 16'hFFFF);
                ddr_write_beat(REG0_BASE + 40'h8400 + b*16, wb, 16'hFFFF);
            end
            write_cmd(REG1_BASE + 40'h6000, 0,
                mk_load_w(V3_WAIT_ALL, 2'd0, 2'd2,
                          V3_WTGT_VEC_LUT16_A, 24'h800, 16'd32, 12'd0,
                          V3_WTGT_VEC_LUT16_B, 24'h840, 16'd32, 12'd0));
            // Pool0[0] + Pool1[16] -> Pool0[256] (relu=0) and Pool0[320] (relu=1)
            write_cmd(REG1_BASE + 40'h6000, 1,
                mk_compute(V3_WAIT_W, V3_COP_VEC_LUT16, 2'd0, 1'b0,
                           1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0, 1'b0,
                           1'b0, 1'b0 /*relu=0*/, 12'd16, 1'b0, 1'b0,
                           12'd2, 12'd16, 12'd2, 12'd16, 8'd2,
                           12'd0, 12'd256, 10'd0, 16'd0, 16'd0, 5'd0, 11'd2, 11'd2, 8'd2, 8'd0));
            write_cmd(REG1_BASE + 40'h6000, 2,
                mk_compute(V3_WAIT_C, V3_COP_VEC_LUT16, 2'd0, 1'b0,
                           1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0, 1'b0,
                           1'b0, 1'b1 /*relu=1*/, 12'd16, 1'b0, 1'b0,
                           12'd2, 12'd16, 12'd2, 12'd16, 8'd2,
                           12'd0, 12'd320, 10'd0, 16'd0, 16'd0, 5'd0, 11'd2, 11'd2, 8'd2, 8'd0));
            write_cmd(REG1_BASE + 40'h6000, 3,
                mk_dout(V3_WAIT_C, 2'd3, 28'h600, 1'b0, 1'b0, 16'd32, 16'd32, 12'd256, 11'd16, 8'd2, 11'd2, 12'd2, 20'd64));
            write_cmd(REG1_BASE + 40'h6000, 4,
                mk_dout(V3_WAIT_DOUT, 2'd3, 28'h640, 1'b0, 1'b0, 16'd32, 16'd32, 12'd320, 11'd16, 8'd2, 11'd2, 12'd2, 20'd64));
            write_cmd(REG1_BASE + 40'h6000, 5, mk_barrier(V3_WAIT_ALL, 1'b1));
            load_cmd_bram(REG1_BASE + 40'h6000, 6);
            run_segment(0, 5, "G4-C4-VEC_LUT16");

            errs = 0;
            for (int y = 0; y < 2; y++)
                for (int x = 0; x < 16; x++)
                    for (int cb = 0; cb < 2; cb++) begin
                        automatic logic [127:0] gl = ddr_read_beat(REG3_BASE + 40'h6000 + ((y*16 + x)*2 + cb)*16);
                        automatic logic [127:0] gr = ddr_read_beat(REG3_BASE + 40'h6400 + ((y*16 + x)*2 + cb)*16);
                        for (int k = 0; k < 16; k++) begin
                            automatic int a_idx = int'(g_in [y][x][cb*16 + k]) + 128;
                            automatic int b_idx = int'(g_in2[y][x][cb*16 + k]) + 128;
                            automatic longint sum = (longint'(g_lutA[a_idx]) + longint'(g_lutB[b_idx]) + 64) >>> 7;
                            if ($signed(gl[8*k +: 8]) !== clamp_i8(sum, 1'b0)) errs++;
                            if ($signed(gr[8*k +: 8]) !== clamp_i8(sum, 1'b1)) errs++;
                        end
                    end
            if (errs != 0) $fatal(1, "[G4-C4] FAILED with %0d mismatches!", errs);
            $display("[PASS] G4-C4: COP_VEC_LUT16 (relu=0 CCFM CSP & relu=1 S3, independent src_b_base, 0-LSB EXACT!)");

            // =================================================================
            // C5: din_up2x=1 + dst_cb_off Concat + y_start=2 + 2D Strided Dout
            // =================================================================
            // Source A: 2x8x16ch (16 beats) at REG1+0x7000 -> up2x -> 4x16 cb_off=0 (dst_ch_blks=2)
            // Source B: 4x16x16ch (64 beats) at REG1+0x7200 -> raw -> 4x16 cb_off=1 (dst_ch_blks=2)
            for (int b = 0; b < 16; b++) ddr_write_beat(REG1_BASE + 40'h7000 + b*16, {16{8'(b + 1)}}, 16'hFFFF);
            for (int b = 0; b < 64; b++) ddr_write_beat(REG1_BASE + 40'h7200 + b*16, {16{8'(b + 100)}}, 16'hFFFF);
            // Canary in 2D stride gap beats (row stride=48, row_beats=32 -> gap at beats 32..47 of each row)
            for (int r = 0; r < 4; r++)
                for (int g = 32; g < 48; g++)
                    ddr_write_beat(REG3_BASE + 40'h7000 + (r*48 + g)*16, 128'hA5A5_5A5A_CAFE_BABE_1111_2222_3333_4444, 16'hFFFF);

            write_cmd(REG1_BASE + 40'h7800, 0,
                mk_din(V3_WAIT_ALL, 2'd1, 28'h700, 1'b0, V3_PACK_RAW, 1'b0, 1'b1 /*up2x*/, 1'b0,
                       16'd8, 16'd8, 12'd400, 11'd8, 8'd1, 11'd2, 8'd2 /*dst_ch_blks*/, 8'd0 /*cb_off*/, 12'd2, 12'd2 /*y_start*/));
            write_cmd(REG1_BASE + 40'h7800, 1,
                mk_din(V3_WAIT_DIN, 2'd1, 28'h720, 1'b0, V3_PACK_RAW, 1'b0, 1'b0, 1'b0,
                       16'd16, 16'd16, 12'd400, 11'd16, 8'd1, 11'd2, 8'd2, 8'd1 /*cb_off=1*/, 12'd4, 12'd2));
            write_cmd(REG1_BASE + 40'h7800, 2,
                mk_dout(V3_WAIT_DIN, 2'd3, 28'h700, 1'b0, 1'b0,
                        16'd32, 16'd48 /*2D stride*/, 12'd400, 11'd16, 8'd2, 11'd2, 12'd4, 20'd128, 12'd2));
            write_cmd(REG1_BASE + 40'h7800, 3, mk_barrier(V3_WAIT_ALL, 1'b1));
            load_cmd_bram(REG1_BASE + 40'h7800, 4);
            run_segment(0, 3, "G4-C5-UP2X_CONCAT");

            errs = 0;
            for (int y = 0; y < 4; y++) begin
                for (int x = 0; x < 16; x++) begin
                    automatic logic [127:0] b0 = ddr_read_beat(REG3_BASE + 40'h7000 + (y*48 + x*2 + 0)*16);
                    automatic logic [127:0] b1 = ddr_read_beat(REG3_BASE + 40'h7000 + (y*48 + x*2 + 1)*16);
                    automatic logic [127:0] e0 = {16{8'((y/2)*8 + (x/2) + 1)}};
                    automatic logic [127:0] e1 = {16{8'(y*16 + x + 100)}};
                    if (b0 !== e0 || b1 !== e1) begin
                        if (errs < 8) $display("[C5 MISMATCH] y=%0d x=%0d b0=%032h(e=%032h) b1=%032h(e=%032h)", y, x, b0, e0, b1, e1);
                        errs++;
                    end
                end
                for (int g = 32; g < 48; g++)
                    if (ddr_read_beat(REG3_BASE + 40'h7000 + (y*48 + g)*16) !== 128'hA5A5_5A5A_CAFE_BABE_1111_2222_3333_4444)
                        $fatal(1, "[G4-C5] 2D strided gap overwritten at row=%0d g=%0d!", y, g);
            end
            if (errs != 0) $fatal(1, "[G4-C5] FAILED with %0d mismatches!", errs);
            $display("[PASS] G4-C5: din_up2x=1 + dst_cb_off Concat + y_start=2 + 2D Strided Dout (0-LSB EXACT!)");

            // =================================================================
            // C6: WTGT_VALID_MASK (tok_base=13, post-LUT zero) +
            //     CMD_DOUT argmax20_en=1 (ch20..31 ignored + tie-break + negative!)
            // =================================================================
            // Build 66-beat valid_mask bitmap: bit t = 1 unless (t % 3 == 0)
            for (int b = 0; b < 66; b++) begin
                automatic logic [127:0] vm = 128'd0;
                for (int k = 0; k < 128; k++) begin
                    automatic int t = b*128 + k;
                    vm[k] = ((t % 3) != 0);
                end
                ddr_write_beat(REG0_BASE + 40'h9000 + b*16, vm, 16'hFFFF);
            end
            // Input 16 tokens x 16ch at REG1+0x8000 (all 0 -> non-zero 0x55 after u_din_lut unless masked!)
            for (int t = 0; t < 16; t++) ddr_write_beat(REG1_BASE + 40'h8000 + t*16, 128'd0, 16'hFFFF);

            // Prepare 16 tokens in exact enc_score_head 4-beat/token INT16 layout at REG1+0x8200
            // 2 rows x 16 px x 2 ch_blks = 64 beats (8 tokens/row, 2*q = ch0..7 & ch16..23; 2*q+1 = ch8..15 & ch24..31)
            begin
                logic signed [15:0] sc [0:15][0:31];
                logic signed [15:0] exp_max [0:15];
                logic [7:0]         exp_cls [0:15];
                for (int t = 0; t < 16; t++) begin
                    for (int c = 0; c < 32; c++) sc[t][c] = -16'sd2000 + (t * 7) - (c * 13);
                    if (t == 0) begin
                        // Test ch20..31 IGNORED even when +32767!
                        sc[t][20] = 16'sd32767; sc[t][31] = 16'sd32767;
                        sc[t][14] = 16'sd555;
                    end else if (t == 1) begin
                        // Test TIE-BREAKER: ch18 arrives in beat 1 BEFORE ch9 in beat 2 -> MUST pick cls=9!
                        sc[t][18] = 16'sd1234;
                        sc[t][9]  = 16'sd1234;
                        sc[t][25] = 16'sd30000;
                    end else if (t == 2) begin
                        // Test ALL-NEGATIVE signed compare (winner = -123 at cls 19, not -5000!)
                        for (int c = 0; c < 20; c++) sc[t][c] = -16'sd5000 + (c * 10);
                        sc[t][19] = -16'sd123;
                        sc[t][22] = 16'sd9999;
                    end else begin
                        sc[t][t % 20] = 16'sd1000 + (t * 17);
                    end
                    // Compute exact golden ArgMax20
                    exp_max[t] = sc[t][0]; exp_cls[t] = 8'd0;
                    for (int c = 1; c < 20; c++) begin
                        if (sc[t][c] > exp_max[t]) begin
                            exp_max[t] = sc[t][c]; exp_cls[t] = c[7:0];
                        end
                    end
                end
                // Pack into 2 rows x 16 px x 2 ch_blks = 64 beats in DDR
                for (int r = 0; r < 2; r++)
                    for (int q = 0; q < 8; q++) begin
                        automatic int t = r*8 + q;
                        logic [127:0] b00, b01, b10, b11;
                        for (int k = 0; k < 8; k++) begin
                            b00[16*k +: 16] = sc[t][0  + k]; // (2q,   cb=0) ch0..7
                            b01[16*k +: 16] = sc[t][16 + k]; // (2q,   cb=1) ch16..23
                            b10[16*k +: 16] = sc[t][8  + k]; // (2q+1, cb=0) ch8..15
                            b11[16*k +: 16] = sc[t][24 + k]; // (2q+1, cb=1) ch24..31
                        end
                        ddr_write_beat(REG1_BASE + 40'h8200 + (r*32 + (2*q)*2     + 0)*16, b00, 16'hFFFF);
                        ddr_write_beat(REG1_BASE + 40'h8200 + (r*32 + (2*q)*2     + 1)*16, b01, 16'hFFFF);
                        ddr_write_beat(REG1_BASE + 40'h8200 + (r*32 + (2*q + 1)*2 + 0)*16, b10, 16'hFFFF);
                        ddr_write_beat(REG1_BASE + 40'h8200 + (r*32 + (2*q + 1)*2 + 1)*16, b11, 16'hFFFF);
                    end

                write_cmd(REG1_BASE + 40'h9000, 0,
                    mk_load_w(V3_WAIT_ALL, 2'd0, 2'd1, V3_WTGT_VALID_MASK, 24'h900, 16'd66, 12'd0));
                // Din valid_mask_en=1 + lut_en=1 with tok_base=13 -> Pool0[0]
                write_cmd(REG1_BASE + 40'h9000, 1,
                    mk_din(V3_WAIT_W, 2'd1, 28'h800, 1'b0, V3_PACK_RAW, 1'b1 /*lut*/, 1'b0, 1'b1 /*vmask*/,
                           16'd16, 16'd16, 12'd0, 11'd16, 8'd1, 11'd2, 8'd1, 8'd0, 12'd1, 12'd0, 14'd13));
                write_cmd(REG1_BASE + 40'h9000, 2,
                    mk_dout(V3_WAIT_DIN, 2'd3, 28'h800, 1'b0, 1'b0, 16'd16, 16'd16, 12'd0, 11'd16, 8'd1, 11'd2, 12'd1, 20'd16));
                // Din 64-beat score tensor -> Pool1[0], then Dout(argmax20_en=1, total_beats=64 -> writes 4 beats!)
                write_cmd(REG1_BASE + 40'h9000, 3,
                    mk_din(V3_WAIT_DOUT, 2'd1, 28'h820, 1'b1, V3_PACK_RAW, 1'b0, 1'b0, 1'b0,
                           16'd32, 16'd32, 12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd2));
                write_cmd(REG1_BASE + 40'h9000, 4,
                    mk_dout(V3_WAIT_DIN, 2'd3, 28'h840, 1'b1, 1'b1 /*argmax20!*/,
                            16'd32, 16'd32, 12'd0, 11'd16, 8'd2, 11'd2, 12'd2, 20'd64));
                write_cmd(REG1_BASE + 40'h9000, 5, mk_barrier(V3_WAIT_ALL, 1'b1));
                load_cmd_bram(REG1_BASE + 40'h9000, 6);
                run_segment(0, 5, "G4-C6-VMASK_ARGMAX20");

                errs = 0;
                for (int t = 0; t < 16; t++) begin
                    automatic logic [127:0] gvm = ddr_read_beat(REG3_BASE + 40'h8000 + t*16);
                    automatic logic [127:0] evm = (((13 + t) % 3) != 0) ? {16{8'h55}} : 128'd0;
                    if (gvm !== evm) begin
                        $display("[C6-VMASK MISMATCH] t=%0d got=%032h exp=%032h", t, gvm, evm);
                        errs++;
                    end
                end
                for (int b = 0; b < 4; b++) begin
                    automatic logic [127:0] gam = ddr_read_beat(REG3_BASE + 40'h8400 + b*16);
                    for (int s = 0; s < 4; s++) begin
                        automatic int t = b*4 + s;
                        automatic logic [31:0] slot = gam[32*s +: 32];
                        automatic logic [31:0] exp_slot = {8'd0, exp_cls[t], exp_max[t]};
                        if (slot !== exp_slot) begin
                            $display("[C6-ARGMAX20 MISMATCH] t=%0d got=0x%08h (cls=%0d val=%0d) exp=0x%08h (cls=%0d val=%0d)",
                                     t, slot, slot[23:16], $signed(slot[15:0]), exp_slot, exp_cls[t], exp_max[t]);
                            errs++;
                        end
                    end
                end
                if (errs != 0) $fatal(1, "[G4-C6] FAILED with %0d mismatches!", errs);
                $display("[PASS] G4-C6: WTGT_VALID_MASK (tok_base=13, post-LUT zero) + ArgMax20 (tie-break & neg INT16 0-LSB EXACT!)");
            end

            // =================================================================
            // C7: 4-Engine Concurrent Overlap vs Serial Speedup Proof
            // =================================================================
            begin
                int t0, cyc_ser, cyc_par;
                mild_stress = 1'b0;
                // Serial version (WAIT_ALL between every engine)
                write_cmd(REG1_BASE + 40'hA000, 0,
                    mk_load_w(V3_WAIT_ALL, 2'd0, 2'd1, V3_WTGT_WBUF0, 24'h100, 16'd128, 12'd0));
                write_cmd(REG1_BASE + 40'hA000, 1,
                    mk_din(V3_WAIT_ALL, 2'd1, 28'h200, 1'b0, V3_PACK_RAW, 1'b0, 1'b0, 1'b0,
                           16'd32, 16'd32, 12'd512, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd4));
                write_cmd(REG1_BASE + 40'hA000, 2,
                    mk_compute(V3_WAIT_ALL, V3_COP_VEC_MAXPOOL, 2'd0, 1'b0,
                               1'b1, 1'b1, 1'b0, 1'b0, 1'b1, 1'b1, 2'd1, 1'b0,
                               1'b0, 1'b0, 12'd0, 1'b0, 1'b0,
                               12'd2, 12'd8, 12'd4, 12'd16, 8'd2,
                               12'd16, 12'd1024, 10'd0, 16'd0, 16'd0, 5'd0, 11'd2, 11'd2, 8'd2, 8'd0));
                write_cmd(REG1_BASE + 40'hA000, 3,
                    mk_dout(V3_WAIT_ALL, 2'd3, 28'h900, 1'b0, 1'b0, 16'd32, 16'd32, 12'd0, 11'd16, 8'd2, 11'd2, 12'd4, 20'd128));
                write_cmd(REG1_BASE + 40'hA000, 4, mk_barrier(V3_WAIT_ALL, 1'b1));

                // Concurrent version (WAIT_NONE -> all 4 engines fire back-to-back!)
                write_cmd(REG1_BASE + 40'hA000, 5,
                    mk_load_w(V3_WAIT_NONE, 2'd0, 2'd1, V3_WTGT_WBUF0, 24'h100, 16'd128, 12'd0));
                write_cmd(REG1_BASE + 40'hA000, 6,
                    mk_din(V3_WAIT_NONE, 2'd1, 28'h200, 1'b0, V3_PACK_RAW, 1'b0, 1'b0, 1'b0,
                           16'd32, 16'd32, 12'd512, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd4));
                write_cmd(REG1_BASE + 40'hA000, 7,
                    mk_compute(V3_WAIT_NONE, V3_COP_VEC_MAXPOOL, 2'd0, 1'b0,
                               1'b1, 1'b1, 1'b0, 1'b0, 1'b1, 1'b1, 2'd1, 1'b0,
                               1'b0, 1'b0, 12'd0, 1'b0, 1'b0,
                               12'd2, 12'd8, 12'd4, 12'd16, 8'd2,
                               12'd16, 12'd1024, 10'd0, 16'd0, 16'd0, 5'd0, 11'd2, 11'd2, 8'd2, 8'd0));
                write_cmd(REG1_BASE + 40'hA000, 8,
                    mk_dout(V3_WAIT_NONE, 2'd3, 28'hA00, 1'b0, 1'b0, 16'd32, 16'd32, 12'd0, 11'd16, 8'd2, 11'd2, 12'd4, 20'd128));
                write_cmd(REG1_BASE + 40'hA000, 9, mk_barrier(V3_WAIT_ALL, 1'b1));

                load_cmd_bram(REG1_BASE + 40'hA000, 10);
                t0 = cyc_now; run_segment(0, 4, "G4-C7-SERIAL"); cyc_ser = cyc_now - t0;
                t0 = cyc_now; run_segment(5, 9, "G4-C7-CONCUR"); cyc_par = cyc_now - t0;

                for (int i = 0; i < 128; i++)
                    if (ddr_read_beat(REG3_BASE + 40'h9000 + i*16) !== ddr_read_beat(REG3_BASE + 40'hA000 + i*16))
                        $fatal(1, "[G4-C7] Serial vs Concurrent output mismatch at beat %0d!", i);
                if (!(cyc_par < cyc_ser))
                    $fatal(1, "[G4-C7] Concurrent (%0d cyc) was NOT faster than Serial (%0d cyc)!", cyc_par, cyc_ser);
                $display("[PASS] G4-C7: 4-Engine Concurrent Overlap (%0d cyc vs %0d cyc serial, 0-LSB EXACT, 0 conflicts!)",
                         cyc_par, cyc_ser);
            end
        end

        // =====================================================================
        // PART B: Real-Weight Gate 2 Golden Slice Replay (sim_v3/xsim_slice_*)
        //   Meta file per slice: slice_<i>_meta.hex (8 x 32b ints):
        //     [0] cmd_count, [1] pc_start, [2] pc_end, [3] exp_out_base_sel (0..3),
        //     [4] exp_out_beat_off, [5] exp_out_beats, [6] has_r0, [7] has_r1
        // =====================================================================
        if (real_slice_count > 0) begin
            logic [31:0]  meta [0:7];
            string        f_meta, f_r0, f_r1, f_cmd, f_exp;
            int           n_cmd, pc_s, pc_e, out_bsel, out_boff, out_beats, has_r0, has_r1;
            logic [39:0]  out_base, beat_addr;
            logic [127:0] got_beat;

            mild_stress = 1'b1;
            for (int si = slice_start; si <= slice_end && si < real_slice_count; si++) begin
                f_meta = $sformatf("slice_%0d_meta.hex", si);
                f_r0   = $sformatf("slice_%0d_r0.hex",   si);
                f_r1   = $sformatf("slice_%0d_r1.hex",   si);
                f_cmd  = $sformatf("slice_%0d_cmd.hex",  si);
                f_exp  = $sformatf("slice_%0d_exp.hex",  si);

                $readmemh(f_meta, meta);
                n_cmd     = int'(meta[0]);
                pc_s      = int'(meta[1]);
                pc_e      = int'(meta[2]);
                out_bsel  = int'(meta[3]);
                out_boff  = int'(meta[4]);
                out_beats = int'(meta[5]);
                has_r0    = int'(meta[6]);
                has_r1    = int'(meta[7]);

                if (has_r0) $readmemh(f_r0, mem_r0);
                if (has_r1) $readmemh(f_r1, mem_r1);
                // Place commands at end of REG1 (REG1_BASE + 0x3C0000 -> beat 245760, 256 KB room)
                $readmemh(f_cmd, mem_r1, 245760, 245760 + n_cmd*2 - 1);
                $readmemh(f_exp, exp_buf, 0, out_beats - 1);

                // Clean output window in target region
                case (out_bsel)
                    0: out_base = REG0_BASE;
                    1: out_base = REG1_BASE;
                    2: out_base = REG2_BASE;
                    default: out_base = REG3_BASE;
                endcase
                for (int b = 0; b < out_beats; b++) begin
                    beat_addr = out_base + ((40'(out_boff) + 40'(b)) << 4);
                    ddr_write_beat(beat_addr, 128'hDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF, 16'hFFFF);
                end

                set_base(0, REG0_BASE);
                set_base(1, REG1_BASE);
                set_base(2, REG2_BASE);
                set_base(3, REG3_BASE);
                load_cmd_bram(REG1_BASE + (40'(245760) << 4), n_cmd);
                run_segment(pc_s, pc_e, $sformatf("G4-REAL-SLICE-%0d", si));

                errs = 0;
                for (int b = 0; b < out_beats; b++) begin
                    beat_addr = out_base + ((40'(out_boff) + 40'(b)) << 4);
                    got_beat  = ddr_read_beat(beat_addr);
                    if (got_beat !== exp_buf[b]) begin
                        if (errs < 10)
                            $display("[REAL SLICE %0d MISMATCH] beat=%0d got=%032h exp=%032h", si, b, got_beat, exp_buf[b]);
                        errs++;
                    end
                end
                if (errs != 0)
                    $fatal(1, "[G4-REAL-SLICE-%0d] FAILED with %0d/%0d mismatched beats!", si, errs, out_beats);
                $display("[PASS] G4-REAL-SLICE-%0d: %0d/%0d beats (%0d bytes) 100%% 0-LSB BIT-EXACT vs Gate 2!",
                         si, out_beats, out_beats, out_beats * 16);
            end
        end

        if (proto_err_cnt !== 0)
            $fatal(1, "[GATE4 FAIL] AXI4 protocol errors during Gate 4: %0d!", proto_err_cnt);

        $display("===================================================================");
        $display("[GATE4 PASS] ALL DIRECTED + REAL-WEIGHT (%0d) CMD CHAINS 0-LSB EXACT!", real_slice_count);
        $display("===================================================================");
        $finish;
    end

endmodule
