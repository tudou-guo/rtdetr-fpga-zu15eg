// =============================================================================
// tb_v3_axi_stress.sv — Pre-Synth Gate 3: AXI4 Protocol & Deadlock Stress Suite
// Owned by @vivado-risk-critic (RT-DETRv2 V3.0 "RTD6" Verification)
//
// Strictly verifies all 7 Red-Team AXI4 / Quiesce / Concurrency invariants on
// rtdetr_accel_wrapper (3x 128-bit AXI4 Masters: HP0 wgt, HP1 din, HP2 dout):
//   - Zero 4KB boundary violations, AxLEN <= 63, AxSIZE=4 (16B), INCR, 16B align
//   - Strict 40-bit DDR_HIGH (0x8_xxxx_xxxx) & DDR_LOW (0x0_xxxx_xxxx) addressing
//   - Strict VALID & payload stability while READY==0 (even under SOFT_RST/WDOG!)
//   - Exact WLAST beat count per accepted AW; zero orphan W/B transactions
//   - BVALID write-barrier proof (60-cycle B-hold after WLAST stalls WAIT_DOUT)
//   - In-flight SOFT_RST Quiesce-Drain + full recovery (zero PS8 HP deadlock)
//   - Watchdog timeout -> auto-Quiesce -> full recovery + AXI SLVERR detection
//   - 4-engine concurrent overlap + err_uram_conflict negative audit
// =============================================================================
`timescale 1ns / 1ps
`include "rtdetr_v3_isa.svh"

module tb_v3_axi_stress;

    localparam logic [3:0] V3_WAIT_NONE = 4'b0000;

    // -------------------------------------------------------------------------
    // 1. Matched 250 MHz (aclk) / 500 MHz (clk_2x) Clocks & Resets
    // -------------------------------------------------------------------------
    logic aclk = 1'b0, clk_2x = 1'b0;
    logic aresetn = 1'b0, rst_2x_n = 1'b0;

    always begin
        #1.0; clk_2x = 1'b1; aclk = 1'b1;
        #1.0; clk_2x = 1'b0;
        #1.0; clk_2x = 1'b1; aclk = 1'b0;
        #1.0; clk_2x = 1'b0;
    end

    // -------------------------------------------------------------------------
    // 2. DUT Interface Signals (rtdetr_accel_wrapper V3.0)
    // -------------------------------------------------------------------------
    // AXI4-Lite Control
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

    // HP0: m_axi_wgt (Read-Only, 128-bit, 40-bit addr, ID_WIDTH=1)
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

    // HP1: m_axi_din (Read-Only, 128-bit, 40-bit addr, ID_WIDTH=1)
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

    // HP2: m_axi_dout (Write-Only, 128-bit, 40-bit addr, ID_WIDTH=1)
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
    // 3. 4-Region 40-bit DDR Memory Model (Covers DDR_HIGH 0x8_xxxx & DDR_LOW!)
    //    Each region = 256 KB (16,384 x 128-bit beats)
    // -------------------------------------------------------------------------
    localparam logic [39:0] REG0_BASE = 40'h8_0000_0000; // BASE0: Weights / LUTs / Cmds
    localparam logic [39:0] REG1_BASE = 40'h8_0010_0000; // BASE1: Input / Cmd Load (40-bit HIGH)
    localparam logic [39:0] REG2_BASE = 40'h8_0020_0000; // BASE2: Transient NC Pool (40-bit HIGH)
    localparam logic [39:0] REG3_BASE = 40'h0_0030_0000; // BASE3: Output Pool (DDR_LOW)
    localparam int          REG_BEATS = 16384;

    logic [127:0] mem_r0 [0:REG_BEATS-1];
    logic [127:0] mem_r1 [0:REG_BEATS-1];
    logic [127:0] mem_r2 [0:REG_BEATS-1];
    logic [127:0] mem_r3 [0:REG_BEATS-1];

    function automatic logic [127:0] ddr_read_beat(input logic [39:0] addr);
        logic [39:0] off;
        if (addr[3:0] != 4'd0) begin
            $fatal(1, "[DDR_BFM] Unaligned 128b READ at 0x%010h", addr);
        end
        if (addr >= REG0_BASE && addr < REG0_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG0_BASE) >> 4;
            return mem_r0[off[13:0]];
        end else if (addr >= REG1_BASE && addr < REG1_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG1_BASE) >> 4;
            return mem_r1[off[13:0]];
        end else if (addr >= REG2_BASE && addr < REG2_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG2_BASE) >> 4;
            return mem_r2[off[13:0]];
        end else if (addr >= REG3_BASE && addr < REG3_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG3_BASE) >> 4;
            return mem_r3[off[13:0]];
        end else begin
            $fatal(1, "[DDR_BFM] OUT-OF-RANGE 40-bit READ at 0x%010h", addr);
            return 128'hDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF;
        end
    endfunction

    task automatic ddr_write_beat(
        input logic [39:0]  addr,
        input logic [127:0] data,
        input logic [15:0]  strb
    );
        logic [39:0]  off;
        logic [127:0] cur;
        if (addr[3:0] != 4'd0) begin
            $fatal(1, "[DDR_BFM] Unaligned 128b WRITE at 0x%010h", addr);
        end
        if (strb == 16'h0000) return; // Zero-effect Quiesce write -> must not touch memory!

        if (addr >= REG0_BASE && addr < REG0_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG0_BASE) >> 4;
            cur = mem_r0[off[13:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r0[off[13:0]] = cur;
        end else if (addr >= REG1_BASE && addr < REG1_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG1_BASE) >> 4;
            cur = mem_r1[off[13:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r1[off[13:0]] = cur;
        end else if (addr >= REG2_BASE && addr < REG2_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG2_BASE) >> 4;
            cur = mem_r2[off[13:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r2[off[13:0]] = cur;
        end else if (addr >= REG3_BASE && addr < REG3_BASE + (REG_BEATS * 16)) begin
            off = (addr - REG3_BASE) >> 4;
            cur = mem_r3[off[13:0]];
            for (int b = 0; b < 16; b++) if (strb[b]) cur[8*b +: 8] = data[8*b +: 8];
            mem_r3[off[13:0]] = cur;
        end else begin
            $fatal(1, "[DDR_BFM] OUT-OF-RANGE 40-bit WRITE at 0x%010h (strb=0x%04h)", addr, strb);
        end
    endtask

    task automatic write_cmd_to_ddr(input logic [39:0] addr, input logic [255:0] cmd256);
        ddr_write_beat(addr,          cmd256[127:0],   16'hFFFF);
        ddr_write_beat(addr + 40'd16, cmd256[255:128], 16'hFFFF);
    endtask

    // -------------------------------------------------------------------------
    // 4. Global Protocol Violation Counters & BFM Stress Controls
    // -------------------------------------------------------------------------
    int proto_err_cnt = 0;
    int wgt_ar_bursts = 0, din_ar_bursts = 0, dout_aw_bursts = 0;
    int dout_zero_strb_beats = 0;

    // Stress knobs controlled by tests
    bit stress_en           = 1'b0;
    bit wgt_stall_ar        = 1'b0;
    bit wgt_stall_r         = 1'b0;
    bit din_stall_ar        = 1'b0;
    bit din_stall_r         = 1'b0;
    bit dout_stall_aw       = 1'b0;
    bit dout_stall_w        = 1'b0;
    bit dout_hold_bvalid    = 1'b0;
    int dout_b_extra_delay  = 0;
    bit din_inject_slverr   = 1'b0; // Inject 1 SLVERR beat on next Din R transfer
    int din_ar_seen_cnt     = 0;

    logic [31:0] lfsr = 32'hCAFE_BABE;
    always_ff @(posedge aclk) begin
        if (!aresetn) lfsr <= 32'hCAFE_BABE;
        else          lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    end

    // -------------------------------------------------------------------------
    // 5. Strict AXI4 Read Protocol Checker + Random-Backpressure Slave BFM
    //    (HP0: wgt, HP1: din)
    // -------------------------------------------------------------------------
    // --- HP0 (wgt) ---
    logic [39:0] wgt_ar_q_addr [0:31];
    logic [7:0]  wgt_ar_q_len  [0:31];
    int          wgt_q_head = 0, wgt_q_tail = 0, wgt_q_cnt = 0;
    int          wgt_beat_idx = 0;
    logic        wgt_ar_prev_v = 1'b0;
    logic [39:0] wgt_ar_prev_addr;
    logic [7:0]  wgt_ar_prev_len;
    logic [2:0]  wgt_ar_prev_size;
    logic [1:0]  wgt_ar_prev_burst;
    logic [3:0]  wgt_ar_prev_cache;
    logic [2:0]  wgt_ar_prev_prot;
    logic [0:0]  wgt_ar_prev_id;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            wgt_q_head <= 0; wgt_q_tail <= 0; wgt_q_cnt <= 0; wgt_beat_idx <= 0;
            wgt_ar_prev_v <= 1'b0;
            m_axi_wgt_arready <= 1'b0;
            m_axi_wgt_rvalid  <= 1'b0;
            m_axi_wgt_rdata   <= 128'd0;
            m_axi_wgt_rlast   <= 1'b0;
            m_axi_wgt_rresp   <= 2'b00;
            m_axi_wgt_rid     <= 1'b0;
        end else begin
            // Protocol Check: ARVALID stability
            if (wgt_ar_prev_v) begin
                if (!m_axi_wgt_arvalid ||
                    m_axi_wgt_araddr  !== wgt_ar_prev_addr ||
                    m_axi_wgt_arlen   !== wgt_ar_prev_len  ||
                    m_axi_wgt_arsize  !== wgt_ar_prev_size ||
                    m_axi_wgt_arburst !== wgt_ar_prev_burst ||
                    m_axi_wgt_arcache !== wgt_ar_prev_cache ||
                    m_axi_wgt_arprot  !== wgt_ar_prev_prot ||
                    m_axi_wgt_arid    !== wgt_ar_prev_id) begin
                    $display("[AXI_PROTO_ERR][HP0-WGT] ARVALID/payload changed while ARREADY=0 at t=%0t!", $time);
                    proto_err_cnt++;
                end
            end
            wgt_ar_prev_v     <= m_axi_wgt_arvalid && !m_axi_wgt_arready;
            wgt_ar_prev_addr  <= m_axi_wgt_araddr;
            wgt_ar_prev_len   <= m_axi_wgt_arlen;
            wgt_ar_prev_size  <= m_axi_wgt_arsize;
            wgt_ar_prev_burst <= m_axi_wgt_arburst;
            wgt_ar_prev_cache <= m_axi_wgt_arcache;
            wgt_ar_prev_prot  <= m_axi_wgt_arprot;
            wgt_ar_prev_id    <= m_axi_wgt_arid;

            // Accept AR
            if (m_axi_wgt_arvalid && m_axi_wgt_arready) begin
                int end_in_4k;
                end_in_4k = int'(m_axi_wgt_araddr[11:0]) + ((int'(m_axi_wgt_arlen) + 1) * 16);
                if (end_in_4k > 4096) begin
                    $display("[AXI_PROTO_ERR][HP0-WGT] 4KB BOUNDARY CROSSED! addr=0x%010h len=%0d end=%0d",
                             m_axi_wgt_araddr, m_axi_wgt_arlen, end_in_4k);
                    proto_err_cnt++;
                end
                if (m_axi_wgt_arlen > 8'd63 || m_axi_wgt_arsize !== 3'b100 || m_axi_wgt_arburst !== 2'b01 ||
                    m_axi_wgt_araddr[3:0] !== 4'd0 || m_axi_wgt_arid !== 1'b0 ||
                    m_axi_wgt_arcache !== 4'b0011 || m_axi_wgt_arprot !== 3'b000) begin
                    $display("[AXI_PROTO_ERR][HP0-WGT] Bad AR attr addr=0x%010h len=%0d size=%0d burst=%0d cache=0x%h prot=0x%h id=%0d",
                             m_axi_wgt_araddr, m_axi_wgt_arlen, m_axi_wgt_arsize, m_axi_wgt_arburst,
                             m_axi_wgt_arcache, m_axi_wgt_arprot, m_axi_wgt_arid);
                    proto_err_cnt++;
                end
                wgt_ar_q_addr[wgt_q_tail] <= m_axi_wgt_araddr;
                wgt_ar_q_len[wgt_q_tail]  <= m_axi_wgt_arlen;
                wgt_q_tail                <= (wgt_q_tail + 1) & 31;
                wgt_ar_bursts             <= wgt_ar_bursts + 1;
            end

            // Drive R channel
            begin
                automatic int q_next = wgt_q_cnt + ((m_axi_wgt_arvalid && m_axi_wgt_arready) ? 1 : 0);
                if (m_axi_wgt_rvalid && m_axi_wgt_rready) begin
                    if (m_axi_wgt_rlast) begin
                        wgt_q_head   <= (wgt_q_head + 1) & 31;
                        wgt_beat_idx <= 0;
                        q_next       = q_next - 1;
                        m_axi_wgt_rvalid <= 1'b0;
                    end else begin
                        wgt_beat_idx <= wgt_beat_idx + 1;
                        if (wgt_stall_r || (stress_en && (lfsr[2:0] == 3'd0))) begin
                            m_axi_wgt_rvalid <= 1'b0;
                        end else begin
                            m_axi_wgt_rvalid <= 1'b1;
                            m_axi_wgt_rdata  <= ddr_read_beat(wgt_ar_q_addr[wgt_q_head] + ((wgt_beat_idx + 1) * 16));
                            m_axi_wgt_rlast  <= ((wgt_beat_idx + 1) == int'(wgt_ar_q_len[wgt_q_head]));
                            m_axi_wgt_rresp  <= 2'b00;
                            m_axi_wgt_rid    <= 1'b0;
                        end
                    end
                end else if (!m_axi_wgt_rvalid && (wgt_q_cnt > 0)) begin
                    if (!wgt_stall_r && (!stress_en || (lfsr[1:0] != 2'd0))) begin
                        m_axi_wgt_rvalid <= 1'b1;
                        m_axi_wgt_rdata  <= ddr_read_beat(wgt_ar_q_addr[wgt_q_head] + (wgt_beat_idx * 16));
                        m_axi_wgt_rlast  <= (wgt_beat_idx == int'(wgt_ar_q_len[wgt_q_head]));
                        m_axi_wgt_rresp  <= 2'b00;
                        m_axi_wgt_rid    <= 1'b0;
                    end
                end
                wgt_q_cnt <= q_next;
                m_axi_wgt_arready <= !wgt_stall_ar && (q_next < 28) && (!stress_en || (lfsr[5:3] != 3'd0));
            end
        end
    end

    // --- HP1 (din) ---
    logic [39:0] din_ar_q_addr [0:31];
    logic [7:0]  din_ar_q_len  [0:31];
    int          din_q_head = 0, din_q_tail = 0, din_q_cnt = 0;
    int          din_beat_idx = 0;
    logic        din_ar_prev_v = 1'b0;
    logic [39:0] din_ar_prev_addr;
    logic [7:0]  din_ar_prev_len;
    logic [2:0]  din_ar_prev_size;
    logic [1:0]  din_ar_prev_burst;
    logic [3:0]  din_ar_prev_cache;
    logic [2:0]  din_ar_prev_prot;
    logic [0:0]  din_ar_prev_id;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            din_q_head <= 0; din_q_tail <= 0; din_q_cnt <= 0; din_beat_idx <= 0;
            din_ar_prev_v <= 1'b0;
            m_axi_din_arready <= 1'b0;
            m_axi_din_rvalid  <= 1'b0;
            m_axi_din_rdata   <= 128'd0;
            m_axi_din_rlast   <= 1'b0;
            m_axi_din_rresp   <= 2'b00;
            m_axi_din_rid     <= 1'b0;
        end else begin
            if (din_ar_prev_v) begin
                if (!m_axi_din_arvalid ||
                    m_axi_din_araddr  !== din_ar_prev_addr ||
                    m_axi_din_arlen   !== din_ar_prev_len  ||
                    m_axi_din_arsize  !== din_ar_prev_size ||
                    m_axi_din_arburst !== din_ar_prev_burst ||
                    m_axi_din_arcache !== din_ar_prev_cache ||
                    m_axi_din_arprot  !== din_ar_prev_prot ||
                    m_axi_din_arid    !== din_ar_prev_id) begin
                    $display("[AXI_PROTO_ERR][HP1-DIN] ARVALID/payload changed while ARREADY=0 at t=%0t!", $time);
                    proto_err_cnt++;
                end
            end
            din_ar_prev_v     <= m_axi_din_arvalid && !m_axi_din_arready;
            din_ar_prev_addr  <= m_axi_din_araddr;
            din_ar_prev_len   <= m_axi_din_arlen;
            din_ar_prev_size  <= m_axi_din_arsize;
            din_ar_prev_burst <= m_axi_din_arburst;
            din_ar_prev_cache <= m_axi_din_arcache;
            din_ar_prev_prot  <= m_axi_din_arprot;
            din_ar_prev_id    <= m_axi_din_arid;

            if (m_axi_din_arvalid && m_axi_din_arready) begin
                int end_in_4k;
                end_in_4k = int'(m_axi_din_araddr[11:0]) + ((int'(m_axi_din_arlen) + 1) * 16);
                if (end_in_4k > 4096) begin
                    $display("[AXI_PROTO_ERR][HP1-DIN] 4KB BOUNDARY CROSSED! addr=0x%010h len=%0d end=%0d",
                             m_axi_din_araddr, m_axi_din_arlen, end_in_4k);
                    proto_err_cnt++;
                end
                if (m_axi_din_arlen > 8'd63 || m_axi_din_arsize !== 3'b100 || m_axi_din_arburst !== 2'b01 ||
                    m_axi_din_araddr[3:0] !== 4'd0 || m_axi_din_arid !== 1'b0 ||
                    m_axi_din_arcache !== 4'b0011 || m_axi_din_arprot !== 3'b000) begin
                    $display("[AXI_PROTO_ERR][HP1-DIN] Bad AR attr addr=0x%010h len=%0d size=%0d burst=%0d cache=0x%h prot=0x%h id=%0d",
                             m_axi_din_araddr, m_axi_din_arlen, m_axi_din_arsize, m_axi_din_arburst,
                             m_axi_din_arcache, m_axi_din_arprot, m_axi_din_arid);
                    proto_err_cnt++;
                end
                din_ar_q_addr[din_q_tail] <= m_axi_din_araddr;
                din_ar_q_len[din_q_tail]  <= m_axi_din_arlen;
                din_q_tail                <= (din_q_tail + 1) & 31;
                din_ar_bursts             <= din_ar_bursts + 1;
                din_ar_seen_cnt           <= din_ar_seen_cnt + 1;
            end

            begin
                automatic int q_next = din_q_cnt + ((m_axi_din_arvalid && m_axi_din_arready) ? 1 : 0);
                if (m_axi_din_rvalid && m_axi_din_rready) begin
                    if (m_axi_din_rlast) begin
                        din_q_head   <= (din_q_head + 1) & 31;
                        din_beat_idx <= 0;
                        q_next       = q_next - 1;
                        m_axi_din_rvalid <= 1'b0;
                    end else begin
                        din_beat_idx <= din_beat_idx + 1;
                        if (din_stall_r || (stress_en && (lfsr[8:6] == 3'd0))) begin
                            m_axi_din_rvalid <= 1'b0;
                        end else begin
                            m_axi_din_rvalid <= 1'b1;
                            m_axi_din_rdata  <= ddr_read_beat(din_ar_q_addr[din_q_head] + ((din_beat_idx + 1) * 16));
                            m_axi_din_rlast  <= ((din_beat_idx + 1) == int'(din_ar_q_len[din_q_head]));
                            m_axi_din_rresp  <= din_inject_slverr ? 2'b10 : 2'b00;
                            m_axi_din_rid    <= 1'b0;
                        end
                    end
                end else if (!m_axi_din_rvalid && (din_q_cnt > 0)) begin
                    if (!din_stall_r && (!stress_en || (lfsr[10:9] != 2'd0))) begin
                        m_axi_din_rvalid <= 1'b1;
                        m_axi_din_rdata  <= ddr_read_beat(din_ar_q_addr[din_q_head] + (din_beat_idx * 16));
                        m_axi_din_rlast  <= (din_beat_idx == int'(din_ar_q_len[din_q_head]));
                        m_axi_din_rresp  <= din_inject_slverr ? 2'b10 : 2'b00;
                        m_axi_din_rid    <= 1'b0;
                    end
                end
                din_q_cnt <= q_next;
                m_axi_din_arready <= !din_stall_ar && (q_next < 28) && (!stress_en || (lfsr[13:11] != 3'd0));
            end
        end
    end

    // -------------------------------------------------------------------------
    // 6. Strict AXI4 Write Protocol Checker + Decoupled AW/W/B Slave BFM (HP2)
    // -------------------------------------------------------------------------
    logic [39:0]  dout_aw_q_addr [0:31];
    logic [7:0]   dout_aw_q_len  [0:31];
    int           dout_aw_head = 0, dout_aw_tail = 0, dout_aw_cnt = 0;

    logic [127:0] dout_w_q_data  [0:255];
    logic [15:0]  dout_w_q_strb  [0:255];
    logic         dout_w_q_last  [0:255];
    int           dout_w_head = 0, dout_w_tail = 0, dout_w_cnt = 0;
    int           dout_w_beat_idx = 0;

    int           dout_b_pend = 0;
    int           dout_b_timer = 0;
    int           dout_out_aw_b = 0; // Total AWs accepted minus Bs accepted

    logic         dout_aw_prev_v = 1'b0;
    logic [39:0]  dout_aw_prev_addr;
    logic [7:0]   dout_aw_prev_len;
    logic [2:0]   dout_aw_prev_size;
    logic [1:0]   dout_aw_prev_burst;
    logic [3:0]   dout_aw_prev_cache;
    logic [2:0]   dout_aw_prev_prot;
    logic [0:0]   dout_aw_prev_id;

    logic         dout_w_prev_v = 1'b0;
    logic [127:0] dout_w_prev_data;
    logic [15:0]  dout_w_prev_strb;
    logic         dout_w_prev_last;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            dout_aw_head <= 0; dout_aw_tail <= 0; dout_aw_cnt <= 0;
            dout_w_head  <= 0; dout_w_tail  <= 0; dout_w_cnt  <= 0;
            dout_w_beat_idx <= 0;
            dout_b_pend <= 0; dout_b_timer <= 0; dout_out_aw_b <= 0;
            dout_aw_prev_v <= 1'b0; dout_w_prev_v <= 1'b0;
            m_axi_dout_awready <= 1'b0;
            m_axi_dout_wready  <= 1'b0;
            m_axi_dout_bvalid  <= 1'b0;
            m_axi_dout_bresp   <= 2'b00;
            m_axi_dout_bid     <= 1'b0;
        end else begin
            int aw_c_n, w_c_n, b_p_n, out_ab_n;
            aw_c_n   = dout_aw_cnt;
            w_c_n    = dout_w_cnt;
            b_p_n    = dout_b_pend;
            out_ab_n = dout_out_aw_b;

            // Protocol Check: AWVALID stability
            if (dout_aw_prev_v) begin
                if (!m_axi_dout_awvalid ||
                    m_axi_dout_awaddr  !== dout_aw_prev_addr  ||
                    m_axi_dout_awlen   !== dout_aw_prev_len   ||
                    m_axi_dout_awsize  !== dout_aw_prev_size  ||
                    m_axi_dout_awburst !== dout_aw_prev_burst ||
                    m_axi_dout_awcache !== dout_aw_prev_cache ||
                    m_axi_dout_awprot  !== dout_aw_prev_prot  ||
                    m_axi_dout_awid    !== dout_aw_prev_id) begin
                    $display("[AXI_PROTO_ERR][HP2-DOUT] AWVALID/payload changed while AWREADY=0 at t=%0t!", $time);
                    proto_err_cnt++;
                end
            end
            dout_aw_prev_v     <= m_axi_dout_awvalid && !m_axi_dout_awready;
            dout_aw_prev_addr  <= m_axi_dout_awaddr;
            dout_aw_prev_len   <= m_axi_dout_awlen;
            dout_aw_prev_size  <= m_axi_dout_awsize;
            dout_aw_prev_burst <= m_axi_dout_awburst;
            dout_aw_prev_cache <= m_axi_dout_awcache;
            dout_aw_prev_prot  <= m_axi_dout_awprot;
            dout_aw_prev_id    <= m_axi_dout_awid;

            // Protocol Check: WVALID stability
            if (dout_w_prev_v) begin
                if (!m_axi_dout_wvalid ||
                    m_axi_dout_wdata !== dout_w_prev_data ||
                    m_axi_dout_wstrb !== dout_w_prev_strb ||
                    m_axi_dout_wlast !== dout_w_prev_last) begin
                    $display("[AXI_PROTO_ERR][HP2-DOUT] WVALID/payload changed while WREADY=0 at t=%0t!", $time);
                    proto_err_cnt++;
                end
            end
            dout_w_prev_v    <= m_axi_dout_wvalid && !m_axi_dout_wready;
            dout_w_prev_data <= m_axi_dout_wdata;
            dout_w_prev_strb <= m_axi_dout_wstrb;
            dout_w_prev_last <= m_axi_dout_wlast;

            // Accept AW
            if (m_axi_dout_awvalid && m_axi_dout_awready) begin
                int end_in_4k;
                end_in_4k = int'(m_axi_dout_awaddr[11:0]) + ((int'(m_axi_dout_awlen) + 1) * 16);
                if (end_in_4k > 4096) begin
                    $display("[AXI_PROTO_ERR][HP2-DOUT] 4KB BOUNDARY CROSSED! addr=0x%010h len=%0d end=%0d",
                             m_axi_dout_awaddr, m_axi_dout_awlen, end_in_4k);
                    proto_err_cnt++;
                end
                if (m_axi_dout_awlen > 8'd63 || m_axi_dout_awsize !== 3'b100 || m_axi_dout_awburst !== 2'b01 ||
                    m_axi_dout_awaddr[3:0] !== 4'd0 || m_axi_dout_awid !== 1'b0 ||
                    m_axi_dout_awcache !== 4'b0011 || m_axi_dout_awprot !== 3'b000) begin
                    $display("[AXI_PROTO_ERR][HP2-DOUT] Bad AW attr addr=0x%010h len=%0d size=%0d burst=%0d cache=0x%h prot=0x%h id=%0d",
                             m_axi_dout_awaddr, m_axi_dout_awlen, m_axi_dout_awsize, m_axi_dout_awburst,
                             m_axi_dout_awcache, m_axi_dout_awprot, m_axi_dout_awid);
                    proto_err_cnt++;
                end
                dout_aw_q_addr[dout_aw_tail] <= m_axi_dout_awaddr;
                dout_aw_q_len[dout_aw_tail]  <= m_axi_dout_awlen;
                dout_aw_tail                 <= (dout_aw_tail + 1) & 31;
                aw_c_n                       = aw_c_n + 1;
                out_ab_n                     = out_ab_n + 1;
                dout_aw_bursts               <= dout_aw_bursts + 1;
            end

            // Accept W beat into decoupled W buffer
            if (m_axi_dout_wvalid && m_axi_dout_wready) begin
                dout_w_q_data[dout_w_tail] <= m_axi_dout_wdata;
                dout_w_q_strb[dout_w_tail] <= m_axi_dout_wstrb;
                dout_w_q_last[dout_w_tail] <= m_axi_dout_wlast;
                dout_w_tail                <= (dout_w_tail + 1) & 255;
                w_c_n                      = w_c_n + 1;
                if (m_axi_dout_wstrb == 16'h0000) dout_zero_strb_beats <= dout_zero_strb_beats + 1;
            end

            // Commit 1 paired AW+W beat per cycle to DDR & verify exact WLAST
            if (dout_aw_cnt > 0 && dout_w_cnt > 0) begin
                logic [39:0]  w_addr;
                logic [7:0]   w_len;
                logic         exp_last;
                w_addr   = dout_aw_q_addr[dout_aw_head] + (dout_w_beat_idx * 16);
                w_len    = dout_aw_q_len[dout_aw_head];
                exp_last = (dout_w_beat_idx == int'(w_len));
                if (dout_w_q_last[dout_w_head] !== exp_last) begin
                    $display("[AXI_PROTO_ERR][HP2-DOUT] WLAST MISMATCH! beat=%0d awlen=%0d got_last=%0d addr=0x%010h",
                             dout_w_beat_idx, w_len, dout_w_q_last[dout_w_head], w_addr);
                    proto_err_cnt++;
                end
                ddr_write_beat(w_addr, dout_w_q_data[dout_w_head], dout_w_q_strb[dout_w_head]);
                dout_w_head <= (dout_w_head + 1) & 255;
                w_c_n       = w_c_n - 1;
                if (exp_last) begin
                    dout_aw_head    <= (dout_aw_head + 1) & 31;
                    aw_c_n          = aw_c_n - 1;
                    dout_w_beat_idx <= 0;
                    b_p_n           = b_p_n + 1;
                end else begin
                    dout_w_beat_idx <= dout_w_beat_idx + 1;
                end
            end

            // B response generation (with configurable stress delay / B-hold trap!)
            if (m_axi_dout_bvalid && m_axi_dout_bready) begin
                m_axi_dout_bvalid <= 1'b0;
                out_ab_n          = out_ab_n - 1;
            end else if (!m_axi_dout_bvalid && (b_p_n > 0) && !dout_hold_bvalid) begin
                if (dout_b_timer > 0) begin
                    dout_b_timer <= dout_b_timer - 1;
                end else begin
                    m_axi_dout_bvalid <= 1'b1;
                    m_axi_dout_bresp  <= 2'b00;
                    m_axi_dout_bid    <= 1'b0;
                    b_p_n             = b_p_n - 1;
                    dout_b_timer      <= dout_b_extra_delay + (stress_en ? int'(lfsr[17:14]) : 0);
                end
            end

            dout_aw_cnt   <= aw_c_n;
            dout_w_cnt    <= w_c_n;
            dout_b_pend   <= b_p_n;
            dout_out_aw_b <= out_ab_n;

            m_axi_dout_awready <= !dout_stall_aw && (aw_c_n < 28) && (!stress_en || (lfsr[20:18] != 3'd0));
            m_axi_dout_wready  <= !dout_stall_w  && (w_c_n  < 240) && (!stress_en || (lfsr[23:21] != 3'd0));
        end
    end

    // -------------------------------------------------------------------------
    // 7. AXI4-Lite Master Tasks & Canonical V3.0 Command Builders (matches .hpp)
    // -------------------------------------------------------------------------
    task automatic csr_wr(input logic [5:0] reg_idx, input logic [31:0] val);
        bit aw_done = 0, w_done = 0;
        int guard = 0;
        @(posedge aclk);
        s_axi_ctrl_awaddr  <= {4'd0, reg_idx, 2'b00};
        s_axi_ctrl_awvalid <= 1'b1;
        s_axi_ctrl_wdata   <= val;
        s_axi_ctrl_wstrb   <= 4'hF;
        s_axi_ctrl_wvalid  <= 1'b1;
        while (!(aw_done && w_done)) begin
            @(posedge aclk);
            if (!aw_done && s_axi_ctrl_awvalid && s_axi_ctrl_awready) begin
                aw_done = 1; s_axi_ctrl_awvalid <= 1'b0;
            end
            if (!w_done && s_axi_ctrl_wvalid && s_axi_ctrl_wready) begin
                w_done = 1; s_axi_ctrl_wvalid <= 1'b0;
            end
            guard++;
            if (guard > 200) $fatal(1, "[CSR_WR] TIMEOUT reg=0x%02h", {reg_idx, 2'b00});
        end
        guard = 0;
        while (!s_axi_ctrl_bvalid) begin
            @(posedge aclk);
            guard++;
            if (guard > 200) $fatal(1, "[CSR_WR_B] TIMEOUT reg=0x%02h", {reg_idx, 2'b00});
        end
    endtask

    task automatic csr_rd(input logic [5:0] reg_idx, output logic [31:0] val);
        int guard = 0;
        @(posedge aclk);
        s_axi_ctrl_araddr  <= {4'd0, reg_idx, 2'b00};
        s_axi_ctrl_arvalid <= 1'b1;
        do begin
            @(posedge aclk);
            guard++;
            if (guard > 200) $fatal(1, "[CSR_AR] TIMEOUT reg=0x%02h", {reg_idx, 2'b00});
        end while (!s_axi_ctrl_arready);
        s_axi_ctrl_arvalid <= 1'b0;
        guard = 0;
        while (!s_axi_ctrl_rvalid) begin
            @(posedge aclk);
            guard++;
            if (guard > 200) $fatal(1, "[CSR_R] TIMEOUT reg=0x%02h", {reg_idx, 2'b00});
        end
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

    task automatic wait_stat_bit(input int bit_i, input int max_polls, input string tag);
        logic [31:0] st;
        int p = 0;
        do begin
            csr_rd(CSR_STATUS, st);
            p++;
            if (p > max_polls) $fatal(1, "[%s] TIMEOUT waiting STAT[%0d], st=0x%08h", tag, bit_i, st);
        end while (!st[bit_i]);
    endtask

    task automatic load_cmd_bram(input logic [39:0] phys, input int count);
        csr_wr(CSR_CMD_LOAD_ADDR_LO, phys[31:0]);
        csr_wr(CSR_CMD_LOAD_ADDR_HI, {3'd0, count[12:0], 8'd0, phys[39:32]});
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CMD_LOAD_START));
        wait_stat_bit(STAT_BIT_CMD_LOAD_DONE, 20000, "CMD_LOAD");
    endtask

    task automatic kick_cmd_range(input int pc_start, input int pc_end, input bit wait_done = 1'b1);
        csr_wr(CSR_CMD_PC_RANGE, {4'd0, pc_end[11:0], 4'd0, pc_start[11:0]});
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CMD_START) | (32'd1 << CTRL_BIT_IRQ_EN));
        if (wait_done) wait_stat_bit(STAT_BIT_CMD_DONE, 50000, "CMD_RUN");
    endtask

    function automatic logic [255:0] build_barrier(input logic [3:0] wmask, input logic end_seg);
        logic [255:0] c = '0;
        c[31:0] = {24'd0, end_seg, wmask, V3_OP_NOP_BARRIER};
        return c;
    endfunction

    function automatic logic [255:0] build_load_w1(
        input logic [3:0] wmask, input logic [1:0] bsel,
        input logic [3:0] tgt0, input logic [23:0] off0, input logic [15:0] len0, input logic [11:0] dst0
    );
        logic [255:0] c = '0;
        c[31:0]   = {16'd0, tgt0, 2'd0, bsel, 1'b0, wmask, V3_OP_LOAD_W};
        c[63:32]  = {len0[7:0], off0};
        c[95:64]  = {24'd0, len0[15:8]};
        c[191:160]= {20'd0, dst0};
        return c;
    endfunction

    function automatic logic [255:0] build_din(
        input logic [3:0]  wmask, input logic [1:0] bsel, input logic [27:0] beat_off,
        input logic        dst_pool, input logic [1:0] pmode,
        input logic [15:0] src_row_beats, input logic [15:0] ddr_rstride_beats,
        input logic [11:0] dst_base, input logic [10:0] width_px, input logic [7:0] ch_blks,
        input logic [10:0] dst_rstride, input logic [7:0] dst_ch_blks, input logic [7:0] dst_cb_off,
        input logic [11:0] num_rows
    );
        logic [255:0] c = '0;
        c[31:0]    = {16'd0, 3'b000, pmode, dst_pool, bsel, 1'b0, wmask, V3_OP_DIN};
        c[63:32]   = {4'd0, beat_off};
        c[95:64]   = {src_row_beats, ddr_rstride_beats};
        c[127:96]  = {1'b0, ch_blks, width_px, dst_base};
        c[159:128] = {5'd0, dst_cb_off, dst_ch_blks, dst_rstride};
        c[191:160] = {8'd0, 12'd0, num_rows};
        return c;
    endfunction

    function automatic logic [255:0] build_dout(
        input logic [3:0]  wmask, input logic [1:0] bsel, input logic [27:0] beat_off,
        input logic        src_pool,
        input logic [15:0] dst_row_beats, input logic [15:0] ddr_rstride_beats,
        input logic [11:0] src_base, input logic [10:0] width_px, input logic [7:0] ch_blks,
        input logic [10:0] src_rstride, input logic [11:0] num_rows, input logic [19:0] total_beats
    );
        logic [255:0] c = '0;
        c[31:0]    = {20'd0, 1'b0, src_pool, bsel, 1'b0, wmask, V3_OP_DOUT};
        c[63:32]   = {4'd0, beat_off};
        c[95:64]   = {dst_row_beats, ddr_rstride_beats};
        c[127:96]  = {1'b0, ch_blks, width_px, src_base};
        c[159:128] = {21'd0, src_rstride};
        c[191:160] = {8'd0, 12'd0, num_rows};
        c[223:192] = {12'd0, total_beats};
        return c;
    endfunction

    function automatic logic [255:0] build_compute_maxpool(
        input logic [3:0] wmask, input logic src_pool, input logic dst_pool,
        input logic [11:0] oh, input logic [11:0] ow, input logic [11:0] ih, input logic [11:0] iw,
        input logic [7:0] ic_blks, input logic [11:0] src_base, input logic [11:0] dst_base,
        input logic [10:0] src_rstride, input logic [10:0] dst_rstride
    );
        logic [255:0] c = '0;
        c[31:0]    = {25'd0, wmask, V3_OP_COMPUTE};
        c[63:32]   = {16'd0, 1'b0, 1'b0, 2'd1, 1'b1, 1'b1, 1'b0, 1'b0, dst_pool, src_pool, 1'b0, 2'd0, V3_COP_VEC_MAXPOOL};
        c[95:64]   = {8'hFF, ow, oh};
        c[127:96]  = {ic_blks, iw, ih};
        c[159:128] = {8'd0, dst_base, src_base};
        c[223:192] = {src_rstride, 21'd0};
        c[255:224] = {5'd0, 8'd0, ic_blks, dst_rstride};
        return c;
    endfunction

    // -------------------------------------------------------------------------
    // 8. Main Gate 3 Stress Test Sequence
    // -------------------------------------------------------------------------
    initial begin
        logic [31:0] rd_val, st;
        int errs;

        // Initialize DDR with deterministic guard canary pattern
        for (int i = 0; i < REG_BEATS; i++) begin
            mem_r0[i] = {4{32'hA5A5_0000 ^ i}};
            mem_r1[i] = {4{32'h5A5A_0000 ^ i}};
            mem_r2[i] = {4{32'hC3C3_0000 ^ i}};
            mem_r3[i] = {4{32'h3C3C_0000 ^ i}};
        end

        repeat (8) @(posedge aclk);
        aresetn <= 1'b1; rst_2x_n <= 1'b1;
        repeat (8) @(posedge aclk);

        // =====================================================================
        // TEST 1: IP_ID ("RTD6"), Initial Quiesce & 40-bit BASE CSR Audit
        // =====================================================================
        csr_rd(CSR_IP_ID, rd_val);
        if (rd_val !== V3_IP_ID_VAL)
            $fatal(1, "[G3-T1] BAD IP_ID: got 0x%08h, exp 0x%08h", rd_val, V3_IP_ID_VAL);
        csr_rd(CSR_STATUS, st);
        if (!st[STAT_BIT_AXI_QUIESCED])
            $fatal(1, "[G3-T1] Expected STAT_AXI_QUIESCED=1 after reset, st=0x%08h", st);

        set_base(0, REG0_BASE);
        set_base(1, REG1_BASE);
        set_base(2, REG2_BASE);
        set_base(3, REG3_BASE);
        csr_rd(CSR_BASE1_HI, rd_val);
        if (rd_val[7:0] !== 8'h08)
            $fatal(1, "[G3-T1] 40-bit BASE1_HI readback failed: 0x%08h", rd_val);
        $display("[PASS] G3-T1: IP_ID=0x%08h (RTD6), 40-bit BASE0..3, AXI_QUIESCED=1", V3_IP_ID_VAL);

        // =====================================================================
        // TEST 2 & 3: 4KB Boundary Crossing (0x0FC0 / 0x0FF0 / 0x0FE0) +
        //             >256-beat Multi-Burst Din/Dout Roundtrip + Heavy Stress!
        // =====================================================================
        // Put 320 beats (10 rows x 16 px x 2 ch_blks = 5,120 B) starting at
        // REG2 + 0x0FF0 (1 beat before 4KB boundary!) -> crosses TWO 4KB boundaries!
        // Write back to REG3 + 0x0FE0 (2 beats before 4KB boundary, DDR_LOW!).
        // Also place command program at REG1 + 0x0FC0 (4 beats before 4KB boundary!).
        for (int i = 0; i < 320; i++) begin
            automatic logic [127:0] pat = {32'h1122_0000 + i, 32'h3344_0000 + i, 32'h5566_0000 + i, 32'h7788_0000 + i};
            ddr_write_beat(REG2_BASE + 40'h0FF0 + (i * 16), pat, 16'hFFFF);
        end
        // Guard canaries right before and after output window
        ddr_write_beat(REG3_BASE + 40'h0FD0, 128'hFEED_FACE_CAFE_BABE_1234_5678_9ABC_DEF0, 16'hFFFF);
        ddr_write_beat(REG3_BASE + 40'h0FE0 + (320 * 16), 128'hDEAD_C0DE_8765_4321_FEDC_BA98_7654_3210, 16'hFFFF);

        // Program PC 0..3 at REG1 + 0x0FC0 (crosses 4KB boundary during CMD_LOAD!)
        write_cmd_to_ddr(REG1_BASE + 40'h0FC0 + 0*32,
            build_din(V3_WAIT_ALL, 2'd2, 28'h0FF, 1'b0, V3_PACK_RAW, 16'd32, 16'd32,
                      12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd10));
        write_cmd_to_ddr(REG1_BASE + 40'h0FC0 + 1*32,
            build_dout(V3_WAIT_DIN, 2'd3, 28'h0FE, 1'b0, 16'd32, 16'd32,
                       12'd0, 11'd16, 8'd2, 11'd2, 12'd10, 20'd320));
        write_cmd_to_ddr(REG1_BASE + 40'h0FC0 + 2*32,
            build_barrier(V3_WAIT_ALL, 1'b1));

        stress_en = 1'b1;
        dout_b_extra_delay = 8;
        load_cmd_bram(REG1_BASE + 40'h0FC0, 3);
        kick_cmd_range(0, 2, 1'b1);

        if (dout_out_aw_b !== 0)
            $fatal(1, "[G3-T3] CMD_DONE rose with out_aw_b=%0d > 0!", dout_out_aw_b);

        errs = 0;
        for (int i = 0; i < 320; i++) begin
            automatic logic [127:0] exp = {32'h1122_0000 + i, 32'h3344_0000 + i, 32'h5566_0000 + i, 32'h7788_0000 + i};
            automatic logic [127:0] got = ddr_read_beat(REG3_BASE + 40'h0FE0 + (i * 16));
            if (got !== exp) begin
                if (errs < 8) $display("[G3-T3 MISMATCH] beat=%0d got=%032h exp=%032h", i, got, exp);
                errs++;
            end
        end
        if (ddr_read_beat(REG3_BASE + 40'h0FD0) !== 128'hFEED_FACE_CAFE_BABE_1234_5678_9ABC_DEF0 ||
            ddr_read_beat(REG3_BASE + 40'h0FE0 + (320 * 16)) !== 128'hDEAD_C0DE_8765_4321_FEDC_BA98_7654_3210)
            $fatal(1, "[G3-T3] GUARD CANARY CORRUPTED!");
        if (errs != 0) $fatal(1, "[G3-T3] FAILED with %0d beat mismatches!", errs);
        $display("[PASS] G3-T2/T3: 4KB-crossing CMD_LOAD (0x8_0010_0FC0) + 320-beat Din(0x0FF0)->Dout(0x0FE0) under random backpressure (0 errs, wgt_ar=%0d din_ar=%0d dout_aw=%0d)",
                 wgt_ar_bursts, din_ar_bursts, dout_aw_bursts);

        // =====================================================================
        // TEST 4: Strict BVALID Write-Barrier Trap (60-cyc B-hold after WLAST!)
        //   PC 0: CMD_DOUT (Pool0 -> REG3+0x1000, 32 beats)
        //   PC 1: CMD_DIN  (WAIT_DOUT, REG3+0x1000 -> Pool1, 32 beats)
        //   PC 2: BARRIER(WAIT_ALL, end_seg=1)
        // =====================================================================
        write_cmd_to_ddr(REG1_BASE + 40'h2000 + 0*32,
            build_dout(V3_WAIT_ALL, 2'd3, 28'h100, 1'b0, 16'd32, 16'd32,
                       12'd0, 11'd16, 8'd2, 11'd2, 12'd1, 20'd32));
        write_cmd_to_ddr(REG1_BASE + 40'h2000 + 1*32,
            build_din(V3_WAIT_DOUT, 2'd3, 28'h100, 1'b1, V3_PACK_RAW, 16'd32, 16'd32,
                      12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd1));
        write_cmd_to_ddr(REG1_BASE + 40'h2000 + 2*32,
            build_barrier(V3_WAIT_ALL, 1'b1));

        stress_en = 1'b0;
        dout_b_extra_delay = 0;
        load_cmd_bram(REG1_BASE + 40'h2000, 3);

        // Arm BVALID hold!
        begin
            automatic int ar_snap = din_ar_seen_cnt;
            dout_hold_bvalid = 1'b1;
            kick_cmd_range(0, 2, 1'b0);

            // Wait until all 32 W beats hit DDR (b_pend >= 1)
            begin
                automatic int g = 0;
                while (dout_b_pend == 0) begin
                    @(posedge aclk); g++;
                    if (g > 2000) $fatal(1, "[G3-T4] TIMEOUT waiting for WLAST -> dout_b_pend");
                end
            end
            // Hold BVALID=0 for 60 cycles: DOUT_DONE, CMD_DONE, and dependent DIN AR MUST NOT fire!
            repeat (60) begin
                @(posedge aclk);
                if (din_ar_seen_cnt != ar_snap)
                    $fatal(1, "[G3-T4] FATAL: Dependent CMD_DIN fired BEFORE BVALID completed (WLAST bug!)");
            end
            csr_rd(CSR_STATUS, st);
            if (st[STAT_BIT_DOUT_DONE] || st[STAT_BIT_CMD_DONE])
                $fatal(1, "[G3-T4] FATAL: DOUT_DONE/CMD_DONE rose while BVALID held! st=0x%08h", st);

            // Release BVALID -> dependent Din must now fire and finish cleanly!
            dout_hold_bvalid = 1'b0;
            wait_stat_bit(STAT_BIT_CMD_DONE, 5000, "G3-T4-RELEASE");
            if (din_ar_seen_cnt == ar_snap || dout_out_aw_b != 0)
                $fatal(1, "[G3-T4] Post-BVALID Din did not complete cleanly (din_ar=%0d out_aw_b=%0d)",
                       din_ar_seen_cnt - ar_snap, dout_out_aw_b);
        end
        $display("[PASS] G3-T4: BVALID Write-Barrier 100%% verified (60-cyc B-hold stalled DOUT_DONE & dependent DIN!)");

        // =====================================================================
        // TEST 5: In-Flight SOFT_RST Quiesce-Drain + Full Post-Reset Recovery!
        // =====================================================================
        // Launch long concurrent W (512 beats) + Din (320 beats) + Dout (320 beats) under heavy stalls
        write_cmd_to_ddr(REG1_BASE + 40'h3000 + 0*32,
            build_load_w1(V3_WAIT_NONE, 2'd0, V3_WTGT_WBUF0, 24'h000, 16'd512, 12'd0));
        write_cmd_to_ddr(REG1_BASE + 40'h3000 + 1*32,
            build_din(V3_WAIT_NONE, 2'd2, 28'h0FF, 1'b0, V3_PACK_RAW, 16'd32, 16'd32,
                      12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd10));
        write_cmd_to_ddr(REG1_BASE + 40'h3000 + 2*32,
            build_dout(V3_WAIT_NONE, 2'd3, 28'h200, 1'b1, 16'd32, 16'd32,
                       12'd0, 11'd16, 8'd2, 11'd2, 12'd10, 20'd320));
        write_cmd_to_ddr(REG1_BASE + 40'h3000 + 3*32,
            build_barrier(V3_WAIT_ALL, 1'b1));

        stress_en = 1'b1;
        dout_b_extra_delay = 10;
        load_cmd_bram(REG1_BASE + 40'h3000, 4);
        kick_cmd_range(0, 3, 1'b0);

        // Wait until all 3 AXI ports have active in-flight traffic!
        begin
            automatic int g = 0;
            while (!(wgt_q_cnt > 0 && din_q_cnt > 0 && dout_out_aw_b > 0)) begin
                @(posedge aclk); g++;
                if (g > 1500) break;
            end
        end
        // Assert SOFT_RST mid-flight!
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_SOFT_RST));
        wait_stat_bit(STAT_BIT_AXI_QUIESCED, 5000, "G3-T5-QUIESCE");

        // Verify ZERO lingering AXI transactions on all 3 ports!
        if (wgt_q_cnt !== 0 || din_q_cnt !== 0 || dout_out_aw_b !== 0 || dout_aw_cnt !== 0 || dout_w_cnt !== 0)
            $fatal(1, "[G3-T5] Quiesce lied! wgt_q=%0d din_q=%0d dout_ab=%0d aw=%0d w=%0d",
                   wgt_q_cnt, din_q_cnt, dout_out_aw_b, dout_aw_cnt, dout_w_cnt);

        // Release SOFT_RST & clear errors, then verify full recovery on a fresh 64-beat roundtrip!
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CLR_ERR));
        repeat (4) @(posedge aclk);
        write_cmd_to_ddr(REG1_BASE + 40'h3400 + 0*32,
            build_din(V3_WAIT_ALL, 2'd2, 28'h0FF, 1'b0, V3_PACK_RAW, 16'd32, 16'd32,
                      12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd2));
        write_cmd_to_ddr(REG1_BASE + 40'h3400 + 1*32,
            build_dout(V3_WAIT_DIN, 2'd3, 28'h400, 1'b0, 16'd32, 16'd32,
                       12'd0, 11'd16, 8'd2, 11'd2, 12'd2, 20'd64));
        write_cmd_to_ddr(REG1_BASE + 40'h3400 + 2*32,
            build_barrier(V3_WAIT_ALL, 1'b1));
        load_cmd_bram(REG1_BASE + 40'h3400, 3);
        kick_cmd_range(0, 2, 1'b1);
        for (int i = 0; i < 64; i++) begin
            automatic logic [127:0] exp = {32'h1122_0000 + i, 32'h3344_0000 + i, 32'h5566_0000 + i, 32'h7788_0000 + i};
            automatic logic [127:0] got = ddr_read_beat(REG3_BASE + 40'h4000 + (i * 16));
            if (got !== exp) $fatal(1, "[G3-T5] Post-Quiesce recovery mismatch beat=%0d", i);
        end
        $display("[PASS] G3-T5: In-flight SOFT_RST Quiesce-Drain + full 64-beat recovery (zero_strb_beats=%0d, 0 proto errs)",
                 dout_zero_strb_beats);

        // =====================================================================
        // TEST 6: Watchdog Timeout -> Auto-Quiesce + AXI SLVERR Detection!
        // =====================================================================
        stress_en = 1'b0;
        dout_b_extra_delay = 0;
        csr_wr(CSR_WDOG_LIMIT, 32'd250);
        din_stall_r = 1'b1; // Stall RVALID on HP1 after AR is accepted -> triggers Watchdog!
        kick_cmd_range(0, 2, 1'b0);

        wait_stat_bit(STAT_BIT_ERR_WDOG, 2000, "G3-T6-WDOG");
        // Now release slave stall so Quiesce can legally drain the in-flight R burst per AXI4 spec
        din_stall_r = 1'b0;
        wait_stat_bit(STAT_BIT_AXI_QUIESCED, 2000, "G3-T6-QUIESCE");

        // Disable WDOG, soft-reset + clear error, then inject 1 SLVERR to test STAT_ERR_AXI_RESP
        csr_wr(CSR_WDOG_LIMIT, 32'd0);
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_SOFT_RST));
        wait_stat_bit(STAT_BIT_AXI_QUIESCED, 500, "G3-T6-RST");
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CLR_ERR));
        din_inject_slverr = 1'b1;
        kick_cmd_range(0, 2, 1'b1);
        din_inject_slverr = 1'b0;
        csr_rd(CSR_STATUS, st);
        if (!st[STAT_BIT_ERR_AXI_RESP])
            $fatal(1, "[G3-T6] Expected STAT_ERR_AXI_RESP=1 on SLVERR injection, st=0x%08h", st);
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CLR_ERR));
        $display("[PASS] G3-T6: Watchdog auto-Quiesce + recovery + AXI SLVERR flag verified!");

        // =====================================================================
        // TEST 7: Legal 4-Engine Overlap (err_uram_conf=0) + Illegal Overlap (err_uram_conf=1)
        // =====================================================================
        // Legal: WBUF0 load || Din->Pool0 || Compute(MaxPool Pool1->Pool1? Wait: use Pool1->Pool0? No, Din writes Pool0!)
        // Legal conflict-free mapping:
        //   W -> WBUF0; Din -> Pool0 (Port A); Compute(MaxPool3x3) Pool1-R -> Pool1-W; Dout -> Pool0-R!
        write_cmd_to_ddr(REG1_BASE + 40'h4000 + 0*32,
            build_load_w1(V3_WAIT_NONE, 2'd0, V3_WTGT_WBUF0, 24'h000, 16'd64, 12'd0));
        write_cmd_to_ddr(REG1_BASE + 40'h4000 + 1*32,
            build_din(V3_WAIT_NONE, 2'd2, 28'h100, 1'b0, V3_PACK_RAW, 16'd32, 16'd32,
                      12'd512, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd4));
        write_cmd_to_ddr(REG1_BASE + 40'h4000 + 2*32,
            build_compute_maxpool(V3_WAIT_NONE, 1'b1, 1'b1, 12'd2, 12'd8, 12'd4, 12'd16,
                                  8'd2, 12'd0, 12'd1024, 11'd2, 11'd2));
        write_cmd_to_ddr(REG1_BASE + 40'h4000 + 3*32,
            build_dout(V3_WAIT_NONE, 2'd3, 28'h500, 1'b0, 16'd32, 16'd32,
                       12'd0, 11'd16, 8'd2, 11'd2, 12'd2, 20'd64));
        write_cmd_to_ddr(REG1_BASE + 40'h4000 + 4*32,
            build_barrier(V3_WAIT_ALL, 1'b1));
        stress_en = 1'b1;
        load_cmd_bram(REG1_BASE + 40'h4000, 5);
        kick_cmd_range(0, 4, 1'b1);
        csr_rd(CSR_STATUS, st);
        if (st[STAT_BIT_ERR_URAM_CONF])
            $fatal(1, "[G3-T7] False URAM conflict on legal 4-engine overlap! st=0x%08h", st);

        // Illegal negative test: Din writes Pool0 while Compute writes Pool0 concurrently!
        write_cmd_to_ddr(REG1_BASE + 40'h4400 + 0*32,
            build_din(V3_WAIT_NONE, 2'd2, 28'h100, 1'b0, V3_PACK_RAW, 16'd32, 16'd32,
                      12'd0, 11'd16, 8'd2, 11'd2, 8'd2, 8'd0, 12'd4));
        write_cmd_to_ddr(REG1_BASE + 40'h4400 + 1*32,
            build_compute_maxpool(V3_WAIT_NONE, 1'b1, 1'b0, 12'd2, 12'd8, 12'd4, 12'd16,
                                  8'd2, 12'd0, 12'd0, 11'd2, 11'd2));
        write_cmd_to_ddr(REG1_BASE + 40'h4400 + 2*32,
            build_barrier(V3_WAIT_ALL, 1'b1));
        stress_en = 1'b0;
        load_cmd_bram(REG1_BASE + 40'h4400, 3);
        kick_cmd_range(0, 2, 1'b1);
        csr_rd(CSR_STATUS, st);
        if (!st[STAT_BIT_ERR_URAM_CONF])
            $fatal(1, "[G3-T7] Expected STAT_ERR_URAM_CONF=1 on colliding Din+Compute Pool0 write! st=0x%08h", st);
        csr_wr(CSR_CTRL, (32'd1 << CTRL_BIT_CLR_ERR));
        $display("[PASS] G3-T7: Legal 4-engine overlap (0 conflicts) + Illegal Pool0-W collision caught by err_uram_conflict!");

        // Final Protocol Audit
        if (proto_err_cnt !== 0)
            $fatal(1, "[GATE3 FAIL] Total AXI4 protocol violations = %0d!", proto_err_cnt);
        $display("===================================================================");
        $display("[GATE3 PASS] ALL 7 AXI4 STRESS & QUIESCE TESTS PASSED (0 VIOLATIONS)");
        $display("  Bursts audited: HP0_WGT=%0d, HP1_DIN=%0d, HP2_DOUT=%0d",
                 wgt_ar_bursts, din_ar_bursts, dout_aw_bursts);
        $display("===================================================================");
        $finish;
    end

endmodule
