// =============================================================================
// rtdetr_accel_top.sv
// V3.0 ("RTD6") Hardware-Autonomous RT-DETRv2-R18-DSP Accelerator for XCZU15EG
//
// Converged V3.0-E+ Silicon Architecture (0 edits to pe_tile_core_v2 / onchip_mem_subsys_v2!):
//   - STRICT 560 DSP48E2 (0 added! 512 MAC + 32 Requant + 16 Vec PCOUT->PCIN; L979 DSP leak fixed!)
//   - STRICT 64 URAM288  (0 added! Dual 1 MB 16-bank pools, XOR bank map)
//   - 3x Lean Native 128-bit AXI4 Masters (HP0-R Wgt/Cmd, HP1-R Din, HP2-W Dout, ID_WIDTH=1, 40b)
//     with Boundary Skid Buffers, 4KB Auto-Split, MAX_BURST=64, fifo_lvl AW gate, BVALID barrier,
//     and Deadlock-Proof Quiesce-Drain Soft-Reset / Watchdog FSM!
//   - Static On-Chip 4096 x 256-bit Command BRAM (32 BRAM36 = 128 KB, HP0 zero-arbitration!)
//   - 4 Independent Engine Shadow CSR Banks + 4x 40-bit Dynamic Base Registers + err_uram_conflict
//   - Zero-Pack Din: PACK_RGB3 (640x3->16B @ 1px/cyc), PACK_DENSE8Z, u_din_lut (4 BRAM36),
//     din_up2x (2-bank simultaneous horiz + 2x vert), dst_cb_off Concat, valid_mask (0.5 BRAM36)
//   - FSM-C c_dense_packed=1 (on-chip Stem conv1_1->1_2->1_3->MaxPool relay, 2x URAM density!)
//   - Vec-Fast 0-Added-DSP: 8-px MaxPool3x3, 4-px AvgPool2x2_i16, 8-pair Q8.7 Dual-Tap + 64->128b
//     packing, u_vec_lut16 (8 BRAM36, 1-cyc/16ch, relu_en), 120-LUT 20-class INT16 ArgMax20!
// =============================================================================
`timescale 1ns / 1ps

`include "rtdetr_v3_isa.svh"

module rtdetr_accel_top #(
    parameter int PP_PHYS = 4,   // 4 = B1-b (560 DSP)
    parameter int OCP     = 32,
    parameter int ICP_NZ  = 8
) (
    input  logic         aclk,       // clk_1x (250 MHz fabric/AXI/URAM/BRAM)
    input  logic         aresetn,    // rst_1x_n (HARD reset only for AXI4 Masters!)
    input  logic         clk_2x,     // 500 MHz phase-aligned DSP clock
    input  logic         rst_2x_n,

    // 4 KB AXI4-Lite Control Interface (IP-XACT compliant [11:0])
    input  logic [11:0]  s_axi_ctrl_awaddr,
    input  logic         s_axi_ctrl_awvalid,
    output logic         s_axi_ctrl_awready,
    input  logic [31:0]  s_axi_ctrl_wdata,
    input  logic [3:0]   s_axi_ctrl_wstrb,
    input  logic         s_axi_ctrl_wvalid,
    output logic         s_axi_ctrl_wready,
    output logic [1:0]   s_axi_ctrl_bresp,
    output logic         s_axi_ctrl_bvalid,
    input  logic         s_axi_ctrl_bready,
    input  logic [11:0]  s_axi_ctrl_araddr,
    input  logic         s_axi_ctrl_arvalid,
    output logic         s_axi_ctrl_arready,
    output logic [31:0]  s_axi_ctrl_rdata,
    output logic [1:0]   s_axi_ctrl_rresp,
    output logic         s_axi_ctrl_rvalid,
    input  logic         s_axi_ctrl_rready,

    // HP0: 128-bit Read-Only AXI4 Master (Weights / Index / Param / LUT / Cmd Load)
    output logic [0:0]   m_axi_wgt_arid,
    output logic [39:0]  m_axi_wgt_araddr,
    output logic [7:0]   m_axi_wgt_arlen,
    output logic [2:0]   m_axi_wgt_arsize,
    output logic [1:0]   m_axi_wgt_arburst,
    output logic [0:0]   m_axi_wgt_arlock,
    output logic [3:0]   m_axi_wgt_arcache,
    output logic [2:0]   m_axi_wgt_arprot,
    output logic [3:0]   m_axi_wgt_arqos,
    output logic         m_axi_wgt_arvalid,
    input  logic         m_axi_wgt_arready,
    input  logic [0:0]   m_axi_wgt_rid,
    input  logic [127:0] m_axi_wgt_rdata,
    input  logic [1:0]   m_axi_wgt_rresp,
    input  logic         m_axi_wgt_rlast,
    input  logic         m_axi_wgt_rvalid,
    output logic         m_axi_wgt_rready,

    // HP1: 128-bit Read-Only AXI4 Master (2D Feature Strip Ingress + Zero-Pack)
    output logic [0:0]   m_axi_din_arid,
    output logic [39:0]  m_axi_din_araddr,
    output logic [7:0]   m_axi_din_arlen,
    output logic [2:0]   m_axi_din_arsize,
    output logic [1:0]   m_axi_din_arburst,
    output logic [0:0]   m_axi_din_arlock,
    output logic [3:0]   m_axi_din_arcache,
    output logic [2:0]   m_axi_din_arprot,
    output logic [3:0]   m_axi_din_arqos,
    output logic         m_axi_din_arvalid,
    input  logic         m_axi_din_arready,
    input  logic [0:0]   m_axi_din_rid,
    input  logic [127:0] m_axi_din_rdata,
    input  logic [1:0]   m_axi_din_rresp,
    input  logic         m_axi_din_rlast,
    input  logic         m_axi_din_rvalid,
    output logic         m_axi_din_rready,

    // HP2: 128-bit Write-Only AXI4 Master (2D Feature Strip Egress + ArgMax20)
    output logic [0:0]   m_axi_dout_awid,
    output logic [39:0]  m_axi_dout_awaddr,
    output logic [7:0]   m_axi_dout_awlen,
    output logic [2:0]   m_axi_dout_awsize,
    output logic [1:0]   m_axi_dout_awburst,
    output logic [0:0]   m_axi_dout_awlock,
    output logic [3:0]   m_axi_dout_awcache,
    output logic [2:0]   m_axi_dout_awprot,
    output logic [3:0]   m_axi_dout_awqos,
    output logic         m_axi_dout_awvalid,
    input  logic         m_axi_dout_awready,
    output logic [127:0] m_axi_dout_wdata,
    output logic [15:0]  m_axi_dout_wstrb,
    output logic         m_axi_dout_wlast,
    output logic         m_axi_dout_wvalid,
    input  logic         m_axi_dout_wready,
    input  logic [0:0]   m_axi_dout_bid,
    input  logic [1:0]   m_axi_dout_bresp,
    input  logic         m_axi_dout_bvalid,
    output logic         m_axi_dout_bready,

    output logic         irq_done
);

    localparam int PP_LOG   = 2 * PP_PHYS;
    localparam int PP_PAIRS = PP_PHYS / 2;

    // =========================================================================
    // 1. AXI4-Lite Control Registers (100% aligned to rtdetr_v3_isa.svh)
    // =========================================================================
    logic        reg_soft_rst, reg_irq_en, reg_clr_tot_cyc, reg_clr_err;
    logic        pulse_start_c, pulse_start_w, pulse_start_din, pulse_start_dout;
    logic        pulse_cmd_start, pulse_cmd_load_start;

    // Manual debug CSRs (preserved 100% for unit test / debug)
    logic [31:0] reg_c_mode, reg_c_ohw, reg_c_ihw, reg_c_bases, reg_c_pbase, reg_c_vscale, reg_c_dst_cfg;
    logic [31:0] reg_w_cfg, reg_din_cfg, reg_din_beats, reg_dout_cfg, reg_dout_beats;

    // V3.0 Dynamic Base Addresses & Command Sequencer CSRs
    logic [39:0] reg_base [4];
    logic [31:0] reg_cmd_pc_range;
    logic [31:0] reg_cmd_load_addr_lo, reg_cmd_load_addr_hi;
    logic [31:0] reg_wdog_limit;
    logic [31:0] reg_man_dout_addr_lo, reg_man_dout_addr_hi;

    logic [31:0] reg_cycle_cnt, reg_total_cycles;

    // Status & error wires
    logic c_busy, c_done;
    logic w_busy, w_done;
    logic din_busy, din_done;
    logic dout_busy, dout_done;
    logic cmd_busy, cmd_done;
    logic cmd_load_busy, cmd_load_done;
    logic manual_c_mode;

    logic wgt_quiesced, din_quiesced, dout_quiesced;
    wire  all_axi_quiesced = wgt_quiesced && din_quiesced && dout_quiesced;

    logic err_uram_conf, err_wdog, err_axi_resp;
    logic wgt_err_resp, din_err_resp, dout_err_resp;
    logic [7:0] dbg_wgt_ar, dbg_din_ar, dbg_dout_aw, dbg_dout_b;

    assign irq_done = reg_irq_en && (manual_c_mode ? c_done : cmd_done);

    // -------------------------------------------------------------------------
    // Deadlock-Proof Quiesce-Drain Reset & Watchdog Controller
    //   AXI4 Masters are reset ONLY by hard aresetn.
    //   reg_soft_rst / watchdog -> quiesce_req=1 -> wait all_axi_quiesced -> reset core!
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        Q_IDLE       = 2'd0,
        Q_DRAIN      = 2'd1,
        Q_RESET_CORE = 2'd2
    } q_state_t;

    q_state_t    q_state;
    logic [2:0]  q_rst_cnt;
    logic        quiesce_req;
    logic        q_core_rst_n;
    logic [31:0] wdog_cnt;
    logic        wdog_trip;

    wire any_engine_busy = cmd_busy || cmd_load_busy || c_busy || w_busy || din_busy || dout_busy;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            q_state      <= Q_IDLE;
            q_rst_cnt    <= 3'd0;
            quiesce_req  <= 1'b0;
            q_core_rst_n <= 1'b0;
            wdog_cnt     <= 32'd0;
            wdog_trip    <= 1'b0;
            err_wdog     <= 1'b0;
            err_axi_resp <= 1'b0;
        end else begin
            wdog_trip <= 1'b0;

            if (reg_clr_err) begin
                err_wdog     <= 1'b0;
                err_axi_resp <= 1'b0;
            end else begin
                if (wgt_err_resp || din_err_resp || dout_err_resp) err_axi_resp <= 1'b1;
                if (wdog_trip)                                     err_wdog     <= 1'b1;
            end

            // Watchdog counter (counts while any engine busy and limit != 0)
            if (!any_engine_busy || (reg_wdog_limit == 32'd0) || (q_state != Q_IDLE)) begin
                wdog_cnt <= 32'd0;
            end else if (wdog_cnt + 32'd1 >= reg_wdog_limit) begin
                wdog_trip <= 1'b1;
                wdog_cnt  <= 32'd0;
            end else begin
                wdog_cnt <= wdog_cnt + 32'd1;
            end

            case (q_state)
                Q_IDLE: begin
                    quiesce_req  <= 1'b0;
                    q_core_rst_n <= 1'b1;
                    if (reg_soft_rst || wdog_trip) begin
                        quiesce_req <= 1'b1;
                        q_state     <= Q_DRAIN;
                    end
                end
                Q_DRAIN: begin
                    quiesce_req <= 1'b1;
                    if (all_axi_quiesced) begin
                        q_core_rst_n <= 1'b0;
                        q_rst_cnt    <= 3'd0;
                        q_state      <= Q_RESET_CORE;
                    end
                end
                Q_RESET_CORE: begin
                    quiesce_req  <= 1'b1;
                    q_core_rst_n <= 1'b0;
                    if (q_rst_cnt < 3'd4) begin
                        q_rst_cnt <= q_rst_cnt + 3'd1;
                    end else if (!reg_soft_rst) begin
                        quiesce_req  <= 1'b0;
                        q_core_rst_n <= 1'b1;
                        q_state      <= Q_IDLE;
                    end
                end
                default: q_state <= Q_IDLE;
            endcase
        end
    end

    (* dont_touch = "true" *) logic core_rst_n, pe_rst_n, vec_rst_n;
    always_ff @(posedge aclk) begin
        core_rst_n <= aresetn & q_core_rst_n;
        pe_rst_n   <= aresetn & q_core_rst_n;
        vec_rst_n  <= aresetn & q_core_rst_n;
    end

    // AXI4-Lite Write & Read FSM
    logic        aw_hs, w_hs;
    logic [11:0] aw_addr_lat;
    logic [31:0] w_data_lat;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_ctrl_awready   <= 1'b0; s_axi_ctrl_wready <= 1'b0;
            s_axi_ctrl_bvalid    <= 1'b0; s_axi_ctrl_bresp  <= 2'b00;
            aw_hs <= 1'b0; w_hs <= 1'b0; aw_addr_lat <= 12'd0; w_data_lat <= 32'd0;
            reg_soft_rst         <= 1'b0; reg_irq_en <= 1'b0;
            reg_clr_tot_cyc      <= 1'b0; reg_clr_err <= 1'b0;
            pulse_start_c        <= 1'b0; pulse_start_w <= 1'b0;
            pulse_start_din      <= 1'b0; pulse_start_dout <= 1'b0;
            pulse_cmd_start      <= 1'b0; pulse_cmd_load_start <= 1'b0;
            reg_c_mode <= 32'd0; reg_c_ohw <= 32'd0; reg_c_ihw <= 32'd0;
            reg_c_bases <= 32'd0; reg_c_pbase <= 32'd0; reg_c_vscale <= 32'd0;
            reg_c_dst_cfg <= 32'd0;
            reg_w_cfg <= 32'd0;
            reg_din_cfg <= 32'd0; reg_din_beats <= 32'd0;
            reg_dout_cfg <= 32'd0; reg_dout_beats <= 32'd0;
            for (int bi = 0; bi < 4; bi++) reg_base[bi] <= 40'd0;
            reg_cmd_pc_range     <= 32'd0;
            reg_cmd_load_addr_lo <= 32'd0;
            reg_cmd_load_addr_hi <= 32'd0;
            reg_wdog_limit       <= 32'd0;
            reg_man_dout_addr_lo <= 32'd0;
            reg_man_dout_addr_hi <= 32'd0;
        end else begin
            pulse_start_c        <= 1'b0;
            pulse_start_w        <= 1'b0;
            pulse_start_din      <= 1'b0;
            pulse_start_dout     <= 1'b0;
            pulse_cmd_start      <= 1'b0;
            pulse_cmd_load_start <= 1'b0;
            reg_clr_tot_cyc      <= 1'b0;
            reg_clr_err          <= 1'b0;

            if (!aw_hs && s_axi_ctrl_awvalid && !s_axi_ctrl_bvalid) begin
                s_axi_ctrl_awready <= 1'b1; aw_addr_lat <= s_axi_ctrl_awaddr; aw_hs <= 1'b1;
            end else begin
                s_axi_ctrl_awready <= 1'b0;
            end

            if (!w_hs && s_axi_ctrl_wvalid && !s_axi_ctrl_bvalid) begin
                s_axi_ctrl_wready <= 1'b1; w_data_lat <= s_axi_ctrl_wdata; w_hs <= 1'b1;
            end else begin
                s_axi_ctrl_wready <= 1'b0;
            end

            if (aw_hs && w_hs && !s_axi_ctrl_bvalid) begin
                s_axi_ctrl_bvalid <= 1'b1; s_axi_ctrl_bresp <= 2'b00;
                aw_hs <= 1'b0; w_hs <= 1'b0;
                case (aw_addr_lat[7:2])
                    CSR_CTRL: begin
                        pulse_start_c        <= w_data_lat[CTRL_BIT_START_C];
                        reg_soft_rst         <= w_data_lat[CTRL_BIT_SOFT_RST];
                        reg_irq_en           <= w_data_lat[CTRL_BIT_IRQ_EN];
                        reg_clr_tot_cyc      <= w_data_lat[CTRL_BIT_CLR_TOT_CYC];
                        pulse_start_w        <= w_data_lat[CTRL_BIT_START_W];
                        pulse_start_din      <= w_data_lat[CTRL_BIT_START_DIN];
                        pulse_start_dout     <= w_data_lat[CTRL_BIT_START_DOUT];
                        pulse_cmd_start      <= w_data_lat[CTRL_BIT_CMD_START];
                        pulse_cmd_load_start <= w_data_lat[CTRL_BIT_CMD_LOAD_START];
                        reg_clr_err          <= w_data_lat[CTRL_BIT_CLR_ERR];
                    end
                    CSR_C_MODE:           reg_c_mode           <= w_data_lat;
                    CSR_C_OHW:            reg_c_ohw            <= w_data_lat;
                    CSR_C_IHW:            reg_c_ihw            <= w_data_lat;
                    CSR_C_BASES:          reg_c_bases          <= w_data_lat;
                    CSR_C_PBASE:          reg_c_pbase          <= w_data_lat;
                    CSR_C_VSCALE:         reg_c_vscale         <= w_data_lat;
                    CSR_W_CFG:            reg_w_cfg            <= w_data_lat;
                    CSR_DIN_CFG:          reg_din_cfg          <= w_data_lat;
                    CSR_DIN_BEATS:        reg_din_beats        <= w_data_lat;
                    CSR_DOUT_CFG:         reg_dout_cfg         <= w_data_lat;
                    CSR_DOUT_BEATS:       reg_dout_beats       <= w_data_lat;
                    CSR_C_DST_CFG:        reg_c_dst_cfg        <= w_data_lat;
                    CSR_BASE0_LO:         reg_base[0][31:0]    <= w_data_lat;
                    CSR_BASE0_HI:         reg_base[0][39:32]   <= w_data_lat[7:0];
                    CSR_BASE1_LO:         reg_base[1][31:0]    <= w_data_lat;
                    CSR_BASE1_HI:         reg_base[1][39:32]   <= w_data_lat[7:0];
                    CSR_BASE2_LO:         reg_base[2][31:0]    <= w_data_lat;
                    CSR_BASE2_HI:         reg_base[2][39:32]   <= w_data_lat[7:0];
                    CSR_BASE3_LO:         reg_base[3][31:0]    <= w_data_lat;
                    CSR_BASE3_HI:         reg_base[3][39:32]   <= w_data_lat[7:0];
                    CSR_CMD_PC_RANGE:     reg_cmd_pc_range     <= w_data_lat;
                    CSR_CMD_LOAD_ADDR_LO: reg_cmd_load_addr_lo <= w_data_lat;
                    CSR_CMD_LOAD_ADDR_HI: reg_cmd_load_addr_hi <= w_data_lat;
                    CSR_WDOG_LIMIT:       reg_wdog_limit       <= w_data_lat;
                    CSR_MAN_DOUT_ADDR_LO: reg_man_dout_addr_lo <= w_data_lat;
                    CSR_MAN_DOUT_ADDR_HI: reg_man_dout_addr_hi <= w_data_lat;
                    default: ;
                endcase
            end else if (s_axi_ctrl_bvalid && s_axi_ctrl_bready) begin
                s_axi_ctrl_bvalid <= 1'b0;
            end
        end
    end

    logic        ar_hs;
    logic [11:0] ar_addr_lat;
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_ctrl_arready <= 1'b0; s_axi_ctrl_rvalid <= 1'b0;
            s_axi_ctrl_rresp   <= 2'b00; s_axi_ctrl_rdata <= 32'd0;
            ar_hs <= 1'b0; ar_addr_lat <= 12'd0;
        end else begin
            if (!ar_hs && s_axi_ctrl_arvalid && !s_axi_ctrl_rvalid) begin
                s_axi_ctrl_arready <= 1'b1;
                ar_addr_lat        <= s_axi_ctrl_araddr;
                ar_hs              <= 1'b1;
            end else begin
                s_axi_ctrl_arready <= 1'b0;
            end

            if (ar_hs && !s_axi_ctrl_rvalid) begin
                ar_hs             <= 1'b0;
                s_axi_ctrl_rvalid <= 1'b1;
                s_axi_ctrl_rresp  <= 2'b00;
                case (ar_addr_lat[7:2])
                    CSR_IP_ID:            s_axi_ctrl_rdata <= V3_IP_ID_VAL;
                    CSR_GEOM:             s_axi_ctrl_rdata <= {8'(PP_PHYS), 8'(PP_LOG), 8'(ICP_NZ), 8'(OCP)};
                    CSR_CTRL:             s_axi_ctrl_rdata <= {29'd0, reg_irq_en, reg_soft_rst, 1'b0};
                    CSR_STATUS:           s_axi_ctrl_rdata <= {16'd0,
                                                               cmd_load_done, cmd_load_busy,
                                                               err_axi_resp, err_wdog, err_uram_conf, all_axi_quiesced,
                                                               cmd_done, cmd_busy,
                                                               dout_done, dout_busy, din_done, din_busy,
                                                               w_done, w_busy, c_done, c_busy};
                    CSR_C_MODE:           s_axi_ctrl_rdata <= reg_c_mode;
                    CSR_C_OHW:            s_axi_ctrl_rdata <= reg_c_ohw;
                    CSR_C_IHW:            s_axi_ctrl_rdata <= reg_c_ihw;
                    CSR_C_BASES:          s_axi_ctrl_rdata <= reg_c_bases;
                    CSR_C_PBASE:          s_axi_ctrl_rdata <= reg_c_pbase;
                    CSR_C_VSCALE:         s_axi_ctrl_rdata <= reg_c_vscale;
                    CSR_W_CFG:            s_axi_ctrl_rdata <= reg_w_cfg;
                    CSR_DIN_CFG:          s_axi_ctrl_rdata <= reg_din_cfg;
                    CSR_DIN_BEATS:        s_axi_ctrl_rdata <= reg_din_beats;
                    CSR_DOUT_CFG:         s_axi_ctrl_rdata <= reg_dout_cfg;
                    CSR_DOUT_BEATS:       s_axi_ctrl_rdata <= reg_dout_beats;
                    CSR_CYCLE_CNT:        s_axi_ctrl_rdata <= reg_cycle_cnt;
                    CSR_TOTAL_CYCLES:     s_axi_ctrl_rdata <= reg_total_cycles;
                    CSR_C_DST_CFG:        s_axi_ctrl_rdata <= reg_c_dst_cfg;
                    CSR_BASE0_LO:         s_axi_ctrl_rdata <= reg_base[0][31:0];
                    CSR_BASE0_HI:         s_axi_ctrl_rdata <= {24'd0, reg_base[0][39:32]};
                    CSR_BASE1_LO:         s_axi_ctrl_rdata <= reg_base[1][31:0];
                    CSR_BASE1_HI:         s_axi_ctrl_rdata <= {24'd0, reg_base[1][39:32]};
                    CSR_BASE2_LO:         s_axi_ctrl_rdata <= reg_base[2][31:0];
                    CSR_BASE2_HI:         s_axi_ctrl_rdata <= {24'd0, reg_base[2][39:32]};
                    CSR_BASE3_LO:         s_axi_ctrl_rdata <= reg_base[3][31:0];
                    CSR_BASE3_HI:         s_axi_ctrl_rdata <= {24'd0, reg_base[3][39:32]};
                    CSR_CMD_PC_RANGE:     s_axi_ctrl_rdata <= reg_cmd_pc_range;
                    CSR_CMD_LOAD_ADDR_LO: s_axi_ctrl_rdata <= reg_cmd_load_addr_lo;
                    CSR_CMD_LOAD_ADDR_HI: s_axi_ctrl_rdata <= reg_cmd_load_addr_hi;
                    CSR_WDOG_LIMIT:       s_axi_ctrl_rdata <= reg_wdog_limit;
                    CSR_AXI_DBG:          s_axi_ctrl_rdata <= {dbg_dout_b, dbg_dout_aw, dbg_din_ar, dbg_wgt_ar};
                    CSR_MAN_DOUT_ADDR_LO: s_axi_ctrl_rdata <= reg_man_dout_addr_lo;
                    CSR_MAN_DOUT_ADDR_HI: s_axi_ctrl_rdata <= reg_man_dout_addr_hi;
                    default:              s_axi_ctrl_rdata <= 32'hDEAD_BEEF;
                endcase
            end else if (s_axi_ctrl_rvalid && s_axi_ctrl_rready) begin
                s_axi_ctrl_rvalid <= 1'b0;
            end
        end
    end

    // =========================================================================
    // 2. XPM On-Chip Memory Subsystem (UNCHANGED 64 URAM + 49 BRAM36)
    // =========================================================================
    logic          p0_we [16], p0_re [16], p1_we [16], p1_re [16];
    logic [11:0]   p0_waddr [16], p0_raddr [16], p1_waddr [16], p1_raddr [16];
    logic [127:0]  p0_wdata [16], p0_rdata [16], p1_wdata [16], p1_rdata [16];

    logic          wbuf_we [2], wbuf_re [2];
    logic [11:0]   wbuf_waddr [2];
    logic [127:0]  wbuf_wdata [2];
    logic [8:0]    wbuf_raddr_g [4];
    logic [255:0]  wbuf_rdata_g [2][4];

    logic          ibuf_we [2][4];
    logic [8:0]    ibuf_waddr [2][4];
    logic [95:0]   ibuf_wdata [2][4];
    logic          ibuf_re [2];
    logic [8:0]    ibuf_raddr_g [4];
    logic [95:0]   ibuf_rdata_g [2][4];

    logic          param_we, param_re;
    logic [9:0]    param_waddr, param_raddr;
    logic [127:0]  param_wdata, param_rdata;

    onchip_mem_subsys_v2 u_mem (
        .clk(aclk), .rst_n(core_rst_n),
        .p0_we(p0_we), .p0_waddr(p0_waddr), .p0_wdata(p0_wdata),
        .p0_re(p0_re), .p0_raddr(p0_raddr), .p0_rdata(p0_rdata),
        .p1_we(p1_we), .p1_waddr(p1_waddr), .p1_wdata(p1_wdata),
        .p1_re(p1_re), .p1_raddr(p1_raddr), .p1_rdata(p1_rdata),
        .wbuf_we(wbuf_we), .wbuf_waddr(wbuf_waddr), .wbuf_wdata(wbuf_wdata),
        .wbuf_re(wbuf_re), .wbuf_raddr_g(wbuf_raddr_g), .wbuf_rdata_g(wbuf_rdata_g),
        .ibuf_we(ibuf_we), .ibuf_waddr(ibuf_waddr), .ibuf_wdata(ibuf_wdata),
        .ibuf_re(ibuf_re), .ibuf_raddr_g(ibuf_raddr_g), .ibuf_rdata_g(ibuf_rdata_g),
        .param_we(param_we), .param_waddr(param_waddr), .param_wdata(param_wdata),
        .param_re(param_re), .param_raddr(param_raddr), .param_rdata(param_rdata),
        .dw_we(1'b0), .dw_waddr(10'd0), .dw_wdata(128'd0),
        .dw_re(1'b0), .dw_raddr(10'd0), .dw_rdata()
    );

    // =========================================================================
    // 3. Static On-Chip Command BRAM (4096 x 256-bit = 32 BRAM36 = 128 KB)
    //    2 x (4096 x 128b) SDP BRAM36, READ_LATENCY_B=2 -> 0 HP0 arbitration!
    // =========================================================================
    logic         cmd_bram_we_lo, cmd_bram_we_hi;
    logic [11:0]  cmd_bram_waddr, cmd_pc;
    logic [127:0] cmd_bram_wdata;
    logic [127:0] cmd_bram_rdata_lo, cmd_bram_rdata_hi;

    xpm_memory_sdpram #(
        .ADDR_WIDTH_A        (12),
        .ADDR_WIDTH_B        (12),
        .BYTE_WRITE_WIDTH_A  (128),
        .CASCADE_HEIGHT      (1),
        .CLOCKING_MODE       ("common_clock"),
        .ECC_MODE            ("no_ecc"),
        .MEMORY_OPTIMIZATION ("true"),
        .MEMORY_PRIMITIVE    ("block"),
        .MEMORY_SIZE         (524288), // 4096 x 128b = 16 BRAM36
        .READ_DATA_WIDTH_B   (128),
        .READ_LATENCY_B      (2),
        .WRITE_DATA_WIDTH_A  (128),
        .WRITE_MODE_B        ("read_first")
    ) u_cmd_bram_lo (
        .clka(aclk), .clkb(aclk), .rstb(1'b0),
        .ena(cmd_bram_we_lo), .wea(cmd_bram_we_lo), .addra(cmd_bram_waddr), .dina(cmd_bram_wdata),
        .enb(1'b1), .regceb(1'b1), .addrb(cmd_pc), .doutb(cmd_bram_rdata_lo),
        .injectdbiterra(1'b0), .injectsbiterra(1'b0), .dbiterrb(), .sbiterrb(), .sleep(1'b0)
    );

    xpm_memory_sdpram #(
        .ADDR_WIDTH_A        (12),
        .ADDR_WIDTH_B        (12),
        .BYTE_WRITE_WIDTH_A  (128),
        .CASCADE_HEIGHT      (1),
        .CLOCKING_MODE       ("common_clock"),
        .ECC_MODE            ("no_ecc"),
        .MEMORY_OPTIMIZATION ("true"),
        .MEMORY_PRIMITIVE    ("block"),
        .MEMORY_SIZE         (524288), // 4096 x 128b = 16 BRAM36
        .READ_DATA_WIDTH_B   (128),
        .READ_LATENCY_B      (2),
        .WRITE_DATA_WIDTH_A  (128),
        .WRITE_MODE_B        ("read_first")
    ) u_cmd_bram_hi (
        .clka(aclk), .clkb(aclk), .rstb(1'b0),
        .ena(cmd_bram_we_hi), .wea(cmd_bram_we_hi), .addra(cmd_bram_waddr), .dina(cmd_bram_wdata),
        .enb(1'b1), .regceb(1'b1), .addrb(cmd_pc), .doutb(cmd_bram_rdata_hi),
        .injectdbiterra(1'b0), .injectsbiterra(1'b0), .dbiterrb(), .sbiterrb(), .sleep(1'b0)
    );

    // =========================================================================
    // 4. Three Native 128-bit AXI4 Masters (Hard aresetn + Quiesce-Drain!)
    // =========================================================================
    // HP0 (m_axi_wgt): Shared exclusively between boot-time cmd_load & runtime FSM-W
    logic         wgt_axi_start, wgt_axi_busy;
    logic [39:0]  wgt_axi_addr;
    logic [19:0]  wgt_axi_beats;
    logic [127:0] wgt_axi_tdata;
    logic         wgt_axi_tvalid, wgt_axi_tready, wgt_axi_tlast;

    rtdetr_v3_axi_rd_master #(
        .MAX_BURST       (V3_AXI_MAX_BURST),
        .MAX_OUTSTANDING (8)
    ) u_axi_wgt (
        .clk                  (aclk),
        .rst_n                (aresetn),
        .quiesce_req          (quiesce_req),
        .quiesced             (wgt_quiesced),
        .cmd_start            (wgt_axi_start),
        .cmd_base_addr        (wgt_axi_addr),
        .cmd_row_beats        (wgt_axi_beats),
        .cmd_row_stride_beats (16'd0),
        .cmd_num_rows         (12'd1),
        .cmd_up2x_v           (1'b0),
        .busy                 (wgt_axi_busy),
        .err_resp_pulse       (wgt_err_resp),
        .dbg_ar_inflight      (dbg_wgt_ar),
        .out_tdata            (wgt_axi_tdata),
        .out_tvalid           (wgt_axi_tvalid),
        .out_tready           (wgt_axi_tready),
        .out_tlast            (wgt_axi_tlast),
        .m_axi_arid           (m_axi_wgt_arid),
        .m_axi_araddr         (m_axi_wgt_araddr),
        .m_axi_arlen          (m_axi_wgt_arlen),
        .m_axi_arsize         (m_axi_wgt_arsize),
        .m_axi_arburst        (m_axi_wgt_arburst),
        .m_axi_arlock         (m_axi_wgt_arlock),
        .m_axi_arcache        (m_axi_wgt_arcache),
        .m_axi_arprot         (m_axi_wgt_arprot),
        .m_axi_arqos          (m_axi_wgt_arqos),
        .m_axi_arvalid        (m_axi_wgt_arvalid),
        .m_axi_arready        (m_axi_wgt_arready),
        .m_axi_rid            (m_axi_wgt_rid),
        .m_axi_rdata          (m_axi_wgt_rdata),
        .m_axi_rresp          (m_axi_wgt_rresp),
        .m_axi_rlast          (m_axi_wgt_rlast),
        .m_axi_rvalid         (m_axi_wgt_rvalid),
        .m_axi_rready         (m_axi_wgt_rready)
    );

    // HP1 (m_axi_din): 2D Row-Strided + optional Vertical up2x Read Master
    logic         din_axi_start, din_axi_busy;
    logic [39:0]  din_axi_addr;
    logic [19:0]  din_axi_row_beats;
    logic [15:0]  din_axi_row_stride;
    logic [11:0]  din_axi_num_rows;
    logic         din_axi_up2x_v;
    logic [127:0] din_axi_tdata;
    logic         din_axi_tvalid, din_axi_tready, din_axi_tlast;

    rtdetr_v3_axi_rd_master #(
        .MAX_BURST       (V3_AXI_MAX_BURST),
        .MAX_OUTSTANDING (8)
    ) u_axi_din (
        .clk                  (aclk),
        .rst_n                (aresetn),
        .quiesce_req          (quiesce_req),
        .quiesced             (din_quiesced),
        .cmd_start            (din_axi_start),
        .cmd_base_addr        (din_axi_addr),
        .cmd_row_beats        (din_axi_row_beats),
        .cmd_row_stride_beats (din_axi_row_stride),
        .cmd_num_rows         (din_axi_num_rows),
        .cmd_up2x_v           (din_axi_up2x_v),
        .busy                 (din_axi_busy),
        .err_resp_pulse       (din_err_resp),
        .dbg_ar_inflight      (dbg_din_ar),
        .out_tdata            (din_axi_tdata),
        .out_tvalid           (din_axi_tvalid),
        .out_tready           (din_axi_tready),
        .out_tlast            (din_axi_tlast),
        .m_axi_arid           (m_axi_din_arid),
        .m_axi_araddr         (m_axi_din_araddr),
        .m_axi_arlen          (m_axi_din_arlen),
        .m_axi_arsize         (m_axi_din_arsize),
        .m_axi_arburst        (m_axi_din_arburst),
        .m_axi_arlock         (m_axi_din_arlock),
        .m_axi_arcache        (m_axi_din_arcache),
        .m_axi_arprot         (m_axi_din_arprot),
        .m_axi_arqos          (m_axi_din_arqos),
        .m_axi_arvalid        (m_axi_din_arvalid),
        .m_axi_arready        (m_axi_din_arready),
        .m_axi_rid            (m_axi_din_rid),
        .m_axi_rdata          (m_axi_din_rdata),
        .m_axi_rresp          (m_axi_din_rresp),
        .m_axi_rlast          (m_axi_din_rlast),
        .m_axi_rvalid         (m_axi_din_rvalid),
        .m_axi_rready         (m_axi_din_rready)
    );

    // HP2 (m_axi_dout): Output XPM FIFO + local 10-bit fifo_lvl + 2D Write Master
    logic         out_fifo_wr, out_fifo_full, out_fifo_prog_full, out_fifo_empty;
    logic [128:0] out_fifo_din, out_fifo_dout;
    logic [9:0]   out_fifo_lvl;
    logic         dout_all_pushed;

    logic         dout_axi_start, dout_axi_busy;
    logic [39:0]  dout_axi_addr;
    logic [19:0]  dout_axi_row_beats;
    logic [15:0]  dout_axi_row_stride;
    logic [11:0]  dout_axi_num_rows;
    logic         dout_axi_in_tready;

    xpm_fifo_sync #(
        .FIFO_MEMORY_TYPE  ("block"),
        .FIFO_WRITE_DEPTH  (512),
        .WRITE_DATA_WIDTH  (129),
        .READ_DATA_WIDTH   (129),
        .READ_MODE         ("fwft"),
        .FIFO_READ_LATENCY (0),
        .PROG_FULL_THRESH  (496),
        .USE_ADV_FEATURES  ("0002")
    ) u_out_axis_fifo (
        .wr_clk(aclk), .rst(~core_rst_n),
        .wr_en(out_fifo_wr && !out_fifo_full), .din(out_fifo_din), .full(out_fifo_full),
        .rd_en(dout_axi_in_tready && !out_fifo_empty), .dout(out_fifo_dout), .empty(out_fifo_empty),
        .sleep(1'b0), .injectdbiterr(1'b0), .injectsbiterr(1'b0),
        .almost_empty(), .almost_full(), .data_valid(), .dbiterr(), .overflow(),
        .prog_empty(), .prog_full(out_fifo_prog_full), .rd_data_count(), .rd_rst_busy(), .sbiterr(),
        .underflow(), .wr_ack(), .wr_data_count(), .wr_rst_busy()
    );

    wire out_fifo_push = out_fifo_wr && !out_fifo_full;
    wire out_fifo_pop  = dout_axi_in_tready && !out_fifo_empty;

    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            out_fifo_lvl <= 10'd0;
        end else begin
            case ({out_fifo_push, out_fifo_pop})
                2'b10: out_fifo_lvl <= out_fifo_lvl + 10'd1;
                2'b01: out_fifo_lvl <= out_fifo_lvl - 10'd1;
                default: ;
            endcase
        end
    end

    rtdetr_v3_axi_wr_master #(
        .MAX_BURST       (V3_AXI_MAX_BURST),
        .MAX_OUTSTANDING (8)
    ) u_axi_dout (
        .clk                  (aclk),
        .rst_n                (aresetn),
        .quiesce_req          (quiesce_req),
        .quiesced             (dout_quiesced),
        .cmd_start            (dout_axi_start),
        .cmd_base_addr        (dout_axi_addr),
        .cmd_row_beats        (dout_axi_row_beats),
        .cmd_row_stride_beats (dout_axi_row_stride),
        .cmd_num_rows         (dout_axi_num_rows),
        .busy                 (dout_axi_busy),
        .err_resp_pulse       (dout_err_resp),
        .dbg_aw_inflight      (dbg_dout_aw),
        .dbg_b_inflight       (dbg_dout_b),
        .in_tdata             (out_fifo_dout[127:0]),
        .in_tvalid            (!out_fifo_empty),
        .in_tready            (dout_axi_in_tready),
        .fifo_lvl             (out_fifo_lvl),
        .all_pushed           (dout_all_pushed),
        .m_axi_awid           (m_axi_dout_awid),
        .m_axi_awaddr         (m_axi_dout_awaddr),
        .m_axi_awlen          (m_axi_dout_awlen),
        .m_axi_awsize         (m_axi_dout_awsize),
        .m_axi_awburst        (m_axi_dout_awburst),
        .m_axi_awlock         (m_axi_dout_awlock),
        .m_axi_awcache        (m_axi_dout_awcache),
        .m_axi_awprot         (m_axi_dout_awprot),
        .m_axi_awqos          (m_axi_dout_awqos),
        .m_axi_awvalid        (m_axi_dout_awvalid),
        .m_axi_awready        (m_axi_dout_awready),
        .m_axi_wdata          (m_axi_dout_wdata),
        .m_axi_wstrb          (m_axi_dout_wstrb),
        .m_axi_wlast          (m_axi_dout_wlast),
        .m_axi_wvalid         (m_axi_dout_wvalid),
        .m_axi_wready         (m_axi_dout_wready),
        .m_axi_bid            (m_axi_dout_bid),
        .m_axi_bresp          (m_axi_dout_bresp),
        .m_axi_bvalid         (m_axi_dout_bvalid),
        .m_axi_bready         (m_axi_dout_bready)
    );

    // =========================================================================
    // 5. Micro-ISA Sequencer (FSM-CMD) — 1-Cycle Deterministic Dispatch!
    // =========================================================================
    typedef enum logic [2:0] {
        CMD_IDLE    = 3'd0,
        CMD_WAIT_R1 = 3'd1,
        CMD_WAIT_R2 = 3'd2,
        CMD_DECODE  = 3'd3,
        CMD_FINISH  = 3'd4
    } cmd_state_t;

    cmd_state_t   cmd_state;
    logic [11:0]  cmd_pc_end;
    logic         cmd_fin_d1;

    wire [255:0]  cur_cmd  = {cmd_bram_rdata_hi, cmd_bram_rdata_lo};
    wire [31:0]   cw0      = cur_cmd[31:0];
    wire [31:0]   cw1      = cur_cmd[63:32];
    wire [31:0]   cw2      = cur_cmd[95:64];
    wire [31:0]   cw3      = cur_cmd[127:96];
    wire [31:0]   cw4      = cur_cmd[159:128];
    wire [31:0]   cw5      = cur_cmd[191:160];
    wire [31:0]   cw6      = cur_cmd[223:192];
    wire [31:0]   cw7      = cur_cmd[255:224];

    wire [2:0]    cmd_op   = cw0[2:0];
    wire [3:0]    cmd_wm   = cw0[6:3];
    wire          cmd_eseg = cw0[7];

    wire cmd_wait_ok = (!(cmd_wm[0] && c_busy))
                    && (!(cmd_wm[1] && w_busy))
                    && (!(cmd_wm[2] && din_busy))
                    && (!(cmd_wm[3] && dout_busy));

    wire cmd_eng_ok  = (cmd_op == V3_OP_NOP_BARRIER) ? 1'b1 :
                       (cmd_op == V3_OP_LOAD_W)      ? (!w_busy && !cmd_load_busy) :
                       (cmd_op == V3_OP_DIN)         ? (!din_busy) :
                       (cmd_op == V3_OP_COMPUTE)     ? (!c_busy) :
                       (cmd_op == V3_OP_DOUT)        ? (!dout_busy) : 1'b1;

    wire cmd_fire      = (cmd_state == CMD_DECODE) && cmd_wait_ok && cmd_eng_ok && !quiesce_req;
    wire cmd_fire_w    = cmd_fire && (cmd_op == V3_OP_LOAD_W);
    wire cmd_fire_din  = cmd_fire && (cmd_op == V3_OP_DIN);
    wire cmd_fire_c    = cmd_fire && (cmd_op == V3_OP_COMPUTE);
    wire cmd_fire_dout = cmd_fire && (cmd_op == V3_OP_DOUT);

    assign cmd_busy = (cmd_state != CMD_IDLE);

    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            cmd_state     <= CMD_IDLE;
            cmd_done      <= 1'b0;
            cmd_pc        <= 12'd0;
            cmd_pc_end    <= 12'd0;
            cmd_fin_d1    <= 1'b0;
            manual_c_mode <= 1'b0;
        end else begin
            if (pulse_start_c) manual_c_mode <= 1'b1;
            case (cmd_state)
                CMD_IDLE: begin
                    if (pulse_cmd_start && !cmd_load_busy && !quiesce_req) begin
                        cmd_pc        <= reg_cmd_pc_range[11:0];
                        cmd_pc_end    <= reg_cmd_pc_range[27:16];
                        cmd_done      <= 1'b0;
                        manual_c_mode <= 1'b0;
                        cmd_state     <= CMD_WAIT_R1;
                    end
                end
                CMD_WAIT_R1: cmd_state <= CMD_WAIT_R2;
                CMD_WAIT_R2: cmd_state <= CMD_DECODE;
                CMD_DECODE: begin
                    if (cmd_fire) begin
                        if ((cmd_op == V3_OP_NOP_BARRIER) && cmd_eseg) begin
                            cmd_done  <= 1'b1;
                            cmd_state <= CMD_IDLE;
                        end else if (cmd_pc == cmd_pc_end) begin
                            cmd_fin_d1 <= 1'b1;
                            cmd_state  <= CMD_FINISH;
                        end else begin
                            cmd_pc    <= cmd_pc + 12'd1;
                            cmd_state <= CMD_WAIT_R1;
                        end
                    end
                end
                CMD_FINISH: begin
                    if (cmd_fin_d1) begin
                        cmd_fin_d1 <= 1'b0;
                    end else if (!c_busy && !w_busy && !din_busy && !dout_busy) begin
                        cmd_done  <= 1'b1;
                        cmd_state <= CMD_IDLE;
                    end
                end
                default: cmd_state <= CMD_IDLE;
            endcase
        end
    end

    // =========================================================================
    // 6. FSM-W & Boot-Time Command Loader (HP0)
    //    Supports 1..3 fused sub-transfers per CMD_LOAD_W + all 10 targets!
    // =========================================================================
    logic        w_sub_active;
    logic [1:0]  w_base_sel, w_nsub_tot, w_sub_idx;
    logic [3:0]  w_sub_tgt [3];
    logic [23:0] w_sub_off [3];
    logic [15:0] w_sub_len [3];
    logic [11:0] w_sub_dst [3];
    logic        w_is_manual;
    logic [39:0] w_man_addr;

    logic [3:0]  w_target;
    logic [11:0] w_base;
    logic [15:0] w_beats_tot, w_beat_cnt;
    logic [1:0]  ib_phase;
    logic [8:0]  ib_row_cnt;
    logic [127:0] ib_prev_beat;

    // Shared beat unpacker for SILU_LUT(16x8b), DIN_LUT(16x8b), VEC_LUT16_A/B(8x16b), VALID_MASK(4x32b)
    logic        unpack_busy;
    logic [3:0]  unpack_sub_cnt;
    logic [127:0] unpack_hold;
    logic        w_done_pend;
    logic        w_kick_pend;

    // LUT & ValidMask write strobes
    logic               silu_lut_wr_en;
    logic [7:0]         silu_lut_wr_addr;
    logic signed [7:0]  silu_lut_wr_data;

    logic               din_lut_wr_en;
    logic [7:0]         din_lut_wr_addr;
    logic [7:0]         din_lut_wr_data;

    logic               vec_lut_a_wr_en, vec_lut_b_wr_en;
    logic [7:0]         vec_lut_wr_addr;
    logic signed [15:0] vec_lut_wr_data;

    logic               vmask_wr_en;
    logic [8:0]         vmask_wr_addr;
    logic [31:0]        vmask_wr_data;

    // Command BRAM loader state
    logic [13:0] cmd_ld_beats_tot, cmd_ld_beat_cnt;
    logic        cmd_ld_kick_pend;

    assign wgt_axi_tready = cmd_load_busy ? 1'b1 : (w_sub_active && !unpack_busy && !w_done_pend);

    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            cmd_load_busy    <= 1'b0; cmd_load_done <= 1'b0;
            cmd_ld_beats_tot <= 14'd0; cmd_ld_beat_cnt <= 14'd0; cmd_ld_kick_pend <= 1'b0;
            cmd_bram_we_lo   <= 1'b0; cmd_bram_we_hi <= 1'b0;
            cmd_bram_waddr   <= 12'd0; cmd_bram_wdata <= 128'd0;

            w_busy           <= 1'b0; w_done <= 1'b0;
            w_sub_active     <= 1'b0; w_done_pend <= 1'b0; w_kick_pend <= 1'b0;
            w_base_sel       <= 2'd0; w_nsub_tot <= 2'd0; w_sub_idx <= 2'd0;
            w_is_manual      <= 1'b0; w_man_addr <= 40'd0;
            for (int si = 0; si < 3; si++) begin
                w_sub_tgt[si] <= 4'd0; w_sub_off[si] <= 24'd0;
                w_sub_len[si] <= 16'd0; w_sub_dst[si] <= 12'd0;
            end
            w_target         <= 4'd0; w_base <= 12'd0; w_beats_tot <= 16'd0; w_beat_cnt <= 16'd0;
            ib_phase         <= 2'd0; ib_row_cnt <= 9'd0; ib_prev_beat <= 128'd0;
            unpack_busy      <= 1'b0; unpack_sub_cnt <= 4'd0; unpack_hold <= 128'd0;

            wgt_axi_start    <= 1'b0; wgt_axi_addr <= 40'd0; wgt_axi_beats <= 20'd0;

            for (int bk = 0; bk < 2; bk++) begin
                wbuf_we[bk] <= 1'b0;
                for (int g = 0; g < 4; g++) ibuf_we[bk][g] <= 1'b0;
            end
            param_we         <= 1'b0;
            silu_lut_wr_en   <= 1'b0; silu_lut_wr_addr <= 8'd0; silu_lut_wr_data <= 8'sd0;
            din_lut_wr_en    <= 1'b0; din_lut_wr_addr  <= 8'd0; din_lut_wr_data  <= 8'd0;
            vec_lut_a_wr_en  <= 1'b0; vec_lut_b_wr_en  <= 1'b0;
            vec_lut_wr_addr  <= 8'd0; vec_lut_wr_data  <= 16'sd0;
            vmask_wr_en      <= 1'b0; vmask_wr_addr    <= 9'd0; vmask_wr_data    <= 32'd0;
        end else begin
            // Clear single-cycle strobes
            wgt_axi_start   <= 1'b0;
            cmd_bram_we_lo  <= 1'b0;
            cmd_bram_we_hi  <= 1'b0;
            for (int bk = 0; bk < 2; bk++) begin
                wbuf_we[bk] <= 1'b0;
                for (int g = 0; g < 4; g++) ibuf_we[bk][g] <= 1'b0;
            end
            param_we        <= 1'b0;
            silu_lut_wr_en  <= 1'b0;
            din_lut_wr_en   <= 1'b0;
            vec_lut_a_wr_en <= 1'b0;
            vec_lut_b_wr_en <= 1'b0;
            vmask_wr_en     <= 1'b0;

            // --- Path A: Boot-time Static Command BRAM Loader ---
            if (cmd_load_busy) begin
                if (cmd_ld_kick_pend) begin
                    if (!wgt_axi_busy) begin
                        wgt_axi_start    <= 1'b1;
                        wgt_axi_addr     <= {reg_cmd_load_addr_hi[7:0], reg_cmd_load_addr_lo};
                        wgt_axi_beats    <= {6'd0, cmd_ld_beats_tot};
                        cmd_ld_kick_pend <= 1'b0;
                    end
                end else if (wgt_axi_tvalid && wgt_axi_tready) begin
                    cmd_bram_waddr <= cmd_ld_beat_cnt[12:1];
                    cmd_bram_wdata <= wgt_axi_tdata;
                    if (!cmd_ld_beat_cnt[0]) cmd_bram_we_lo <= 1'b1;
                    else                     cmd_bram_we_hi <= 1'b1;
                    cmd_ld_beat_cnt <= cmd_ld_beat_cnt + 14'd1;
                end else if ((cmd_ld_beat_cnt >= cmd_ld_beats_tot) && !wgt_axi_busy) begin
                    cmd_load_busy <= 1'b0;
                    cmd_load_done <= 1'b1;
                end
            end else if (!w_busy && !cmd_busy && pulse_cmd_load_start && !quiesce_req) begin
                logic [12:0] cnt_cmds;
                cnt_cmds = reg_cmd_load_addr_hi[28:16];
                if (cnt_cmds != 13'd0) begin
                    cmd_load_busy    <= 1'b1;
                    cmd_load_done    <= 1'b0;
                    cmd_ld_beats_tot <= {cnt_cmds, 1'b0};
                    cmd_ld_beat_cnt  <= 14'd0;
                    cmd_ld_kick_pend <= 1'b1;
                end
            end else if (!w_busy) begin
                // --- Path B: Start CMD_LOAD_W (from Sequencer or Manual CSR) ---
                if (cmd_fire_w) begin
                    w_busy       <= 1'b1;
                    w_done       <= 1'b0;
                    w_is_manual  <= 1'b0;
                    w_base_sel   <= cw0[9:8];
                    w_nsub_tot   <= cw0[11:10];
                    w_sub_idx    <= 2'd0;
                    w_sub_tgt[0] <= cw0[15:12];
                    w_sub_tgt[1] <= cw0[19:16];
                    w_sub_tgt[2] <= cw0[23:20];
                    w_sub_off[0] <= cw1[23:0];
                    w_sub_len[0] <= {cw2[7:0], cw1[31:24]};
                    w_sub_off[1] <= cw2[31:8];
                    w_sub_len[1] <= cw3[15:0];
                    w_sub_len[2] <= cw3[31:16];
                    w_sub_off[2] <= cw4[23:0];
                    w_sub_dst[0] <= cw5[11:0];
                    w_sub_dst[1] <= cw5[23:12];
                    w_sub_dst[2] <= cw6[11:0];
                    w_sub_active <= 1'b0;
                    w_kick_pend  <= 1'b1;
                end else if (pulse_start_w && !quiesce_req) begin
                    w_busy       <= 1'b1;
                    w_done       <= 1'b0;
                    w_is_manual  <= 1'b1;
                    w_man_addr   <= {reg_cmd_load_addr_hi[7:0], reg_cmd_load_addr_lo};
                    w_nsub_tot   <= 2'd0;
                    w_sub_idx    <= 2'd0;
                    w_sub_tgt[0] <= {1'b0, reg_w_cfg[2:0]};
                    w_sub_dst[0] <= reg_w_cfg[14:3];
                    w_sub_len[0] <= reg_w_cfg[31:16];
                    w_sub_active <= 1'b0;
                    w_kick_pend  <= 1'b1;
                end
            end else begin
                // --- Active FSM-W Sub-transfer Sequencer ---
                if (w_kick_pend) begin
                    if (w_sub_len[w_sub_idx] == 16'd0) begin
                        if (w_sub_idx >= w_nsub_tot) begin
                            w_kick_pend <= 1'b0;
                            w_busy      <= 1'b0;
                            w_done      <= 1'b1;
                        end else begin
                            w_sub_idx <= w_sub_idx + 2'd1;
                        end
                    end else if (!wgt_axi_busy) begin
                        wgt_axi_start <= 1'b1;
                        wgt_axi_addr  <= w_is_manual ? w_man_addr
                                                     : (reg_base[w_base_sel] + {12'd0, w_sub_off[w_sub_idx], 4'b0000});
                        wgt_axi_beats <= {4'd0, w_sub_len[w_sub_idx]};
                        w_target      <= w_sub_tgt[w_sub_idx];
                        w_base        <= w_sub_dst[w_sub_idx];
                        w_beats_tot   <= w_sub_len[w_sub_idx];
                        w_beat_cnt    <= 16'd0;
                        ib_phase      <= 2'd0;
                        ib_row_cnt    <= w_sub_dst[w_sub_idx][8:0];
                        w_kick_pend   <= 1'b0;
                        w_sub_active  <= 1'b1;
                        w_done_pend   <= 1'b0;
                    end
                end else if (w_done_pend) begin
                    // Wait for local write FF commit + HP0 AXI burst cleanly idle
                    if (!wgt_axi_busy) begin
                        w_done_pend  <= 1'b0;
                        w_sub_active <= 1'b0;
                        if (w_sub_idx >= w_nsub_tot) begin
                            w_busy <= 1'b0;
                            w_done <= 1'b1;
                        end else begin
                            w_sub_idx   <= w_sub_idx + 2'd1;
                            w_kick_pend <= 1'b1;
                        end
                    end
                end else if (unpack_busy) begin
                    if (w_target == V3_WTGT_SILU_LUT) begin
                        silu_lut_wr_en   <= 1'b1;
                        silu_lut_wr_addr <= {w_beat_cnt[3:0] - 4'd1, unpack_sub_cnt};
                        silu_lut_wr_data <= $signed(unpack_hold[8*unpack_sub_cnt +: 8]);
                        if (unpack_sub_cnt == 4'd15) begin
                            unpack_busy    <= 1'b0;
                            unpack_sub_cnt <= 4'd0;
                            if (w_beat_cnt >= w_beats_tot) w_done_pend <= 1'b1;
                        end else begin
                            unpack_sub_cnt <= unpack_sub_cnt + 4'd1;
                        end
                    end else if (w_target == V3_WTGT_DIN_LUT) begin
                        din_lut_wr_en   <= 1'b1;
                        din_lut_wr_addr <= {w_beat_cnt[3:0] - 4'd1, unpack_sub_cnt};
                        din_lut_wr_data <= unpack_hold[8*unpack_sub_cnt +: 8];
                        if (unpack_sub_cnt == 4'd15) begin
                            unpack_busy    <= 1'b0;
                            unpack_sub_cnt <= 4'd0;
                            if (w_beat_cnt >= w_beats_tot) w_done_pend <= 1'b1;
                        end else begin
                            unpack_sub_cnt <= unpack_sub_cnt + 4'd1;
                        end
                    end else if (w_target == V3_WTGT_VEC_LUT16_A || w_target == V3_WTGT_VEC_LUT16_B) begin
                        vec_lut_a_wr_en <= (w_target == V3_WTGT_VEC_LUT16_A);
                        vec_lut_b_wr_en <= (w_target == V3_WTGT_VEC_LUT16_B);
                        vec_lut_wr_addr <= {w_beat_cnt[4:0] - 5'd1, unpack_sub_cnt[2:0]};
                        vec_lut_wr_data <= $signed(unpack_hold[16*unpack_sub_cnt[2:0] +: 16]);
                        if (unpack_sub_cnt == 4'd7) begin
                            unpack_busy    <= 1'b0;
                            unpack_sub_cnt <= 4'd0;
                            if (w_beat_cnt >= w_beats_tot) w_done_pend <= 1'b1;
                        end else begin
                            unpack_sub_cnt <= unpack_sub_cnt + 4'd1;
                        end
                    end else begin // V3_WTGT_VALID_MASK: 4 x 32b words per beat
                        vmask_wr_en   <= 1'b1;
                        vmask_wr_addr <= {w_beat_cnt[6:0] - 7'd1, unpack_sub_cnt[1:0]};
                        vmask_wr_data <= unpack_hold[32*unpack_sub_cnt[1:0] +: 32];
                        if (unpack_sub_cnt == 4'd3) begin
                            unpack_busy    <= 1'b0;
                            unpack_sub_cnt <= 4'd0;
                            if (w_beat_cnt >= w_beats_tot) w_done_pend <= 1'b1;
                        end else begin
                            unpack_sub_cnt <= unpack_sub_cnt + 4'd1;
                        end
                    end
                end else if (w_sub_active && wgt_axi_tvalid) begin
                    case (w_target)
                        V3_WTGT_WBUF0: begin
                            wbuf_we[0]    <= 1'b1;
                            wbuf_waddr[0] <= w_base + w_beat_cnt[11:0];
                            wbuf_wdata[0] <= wgt_axi_tdata;
                        end
                        V3_WTGT_WBUF1: begin
                            wbuf_we[1]    <= 1'b1;
                            wbuf_waddr[1] <= w_base + w_beat_cnt[11:0];
                            wbuf_wdata[1] <= wgt_axi_tdata;
                        end
                        V3_WTGT_IBUF0, V3_WTGT_IBUF1: begin
                            logic bk_i;
                            bk_i = (w_target == V3_WTGT_IBUF1);
                            ib_prev_beat <= wgt_axi_tdata;
                            if (ib_phase == 2'd0) begin
                                ibuf_we[bk_i][0]    <= 1'b1;
                                ibuf_waddr[bk_i][0] <= ib_row_cnt;
                                ibuf_wdata[bk_i][0] <= wgt_axi_tdata[95:0];
                                ib_phase            <= 2'd1;
                            end else if (ib_phase == 2'd1) begin
                                ibuf_we[bk_i][1]    <= 1'b1;
                                ibuf_waddr[bk_i][1] <= ib_row_cnt;
                                ibuf_wdata[bk_i][1] <= {wgt_axi_tdata[63:0], ib_prev_beat[127:96]};
                                ib_phase            <= 2'd2;
                            end else begin
                                ibuf_we[bk_i][2]    <= 1'b1;
                                ibuf_waddr[bk_i][2] <= ib_row_cnt;
                                ibuf_wdata[bk_i][2] <= {wgt_axi_tdata[31:0], ib_prev_beat[127:64]};
                                ibuf_we[bk_i][3]    <= 1'b1;
                                ibuf_waddr[bk_i][3] <= ib_row_cnt;
                                ibuf_wdata[bk_i][3] <= wgt_axi_tdata[127:32];
                                ib_phase            <= 2'd0;
                                ib_row_cnt          <= ib_row_cnt + 9'd1;
                            end
                        end
                        V3_WTGT_PARAM: begin
                            param_we    <= 1'b1;
                            param_waddr <= w_base[9:0] + w_beat_cnt[9:0];
                            param_wdata <= wgt_axi_tdata;
                        end
                        V3_WTGT_SILU_LUT, V3_WTGT_DIN_LUT,
                        V3_WTGT_VEC_LUT16_A, V3_WTGT_VEC_LUT16_B, V3_WTGT_VALID_MASK: begin
                            unpack_hold    <= wgt_axi_tdata;
                            unpack_busy    <= 1'b1;
                            unpack_sub_cnt <= 4'd0;
                        end
                        default: ;
                    endcase

                    w_beat_cnt <= w_beat_cnt + 16'd1;
                    if (w_target <= V3_WTGT_PARAM && (wgt_axi_tlast || (w_beat_cnt + 16'd1 >= w_beats_tot))) begin
                        w_done_pend <= 1'b1;
                    end
                end
            end
        end
    end

    // =========================================================================
    // 7. V2.5 Double-Pumped PE Core (UNCHANGED!) + V3.0 16-DSP VecPost Engine
    // =========================================================================
    logic               pe_sparse_en, pe_valid_in, pe_acc_clear, pe_acc_commit;
    logic [1:0]         pe_act_mode;
    logic               pe_out_i16_en;
    logic               pe_req_stall;
    logic signed [7:0]  pe_act_in   [PP_LOG][16];
    logic [7:0]         pe_w_lo_in  [4][OCP];
    logic [7:0]         pe_w_hi_in  [4][OCP];
    logic [2:0]         pe_idx3_in  [4][OCP];
    logic signed [47:0] active_c48  [OCP];
    logic signed [15:0] active_mult [OCP];
    logic [4:0]         active_sh   [OCP];

    logic               pe_out_valid;
    logic [3:0]         pe_out_beat_idx;
    logic [127:0]       pe_out_word [PP_PAIRS];

    logic c_w_bank;
    logic [7:0] pe_w_lo_s3 [4][OCP];
    logic [7:0] pe_w_hi_s3 [4][OCP];
    logic [2:0] pe_idx3_s3 [4][OCP];
    always_ff @(posedge aclk) begin
        for (int g = 0; g < 4; g++) begin
            for (int oc = 0; oc < OCP; oc++) begin
                if (pe_sparse_en) begin
                    pe_w_lo_s3[g][oc] <= wbuf_rdata_g[c_w_bank][g][8*oc +: 8];
                    pe_w_hi_s3[g][oc] <= 8'd0;
                    pe_idx3_s3[g][oc] <= ibuf_rdata_g[c_w_bank][g][3*oc +: 3];
                end else begin
                    pe_w_lo_s3[g][oc] <= wbuf_rdata_g[0][g][8*oc +: 8];
                    pe_w_hi_s3[g][oc] <= wbuf_rdata_g[1][g][8*oc +: 8];
                    pe_idx3_s3[g][oc] <= 3'd0;
                end
                pe_w_lo_in[g][oc] <= pe_w_lo_s3[g][oc];
                pe_w_hi_in[g][oc] <= pe_w_hi_s3[g][oc];
                pe_idx3_in[g][oc] <= pe_idx3_s3[g][oc];
            end
        end
    end

    pe_tile_core_v2 #(
        .PP_PHYS            (PP_PHYS),
        .OCP                (OCP),
        .ICP_NZ             (ICP_NZ),
        .STAGGER_W_INTERNAL (0)
    ) u_pe_core (
        .clk_1x       (aclk),
        .rst_1x_n     (pe_rst_n),
        .clk_2x       (clk_2x),
        .rst_2x_n     (rst_2x_n),
        .sparse_en    (pe_sparse_en),
        .act_mode     (pe_act_mode),
        .out_i16_en   (pe_out_i16_en),
        .valid_in     (pe_valid_in),
        .acc_clear    (pe_acc_clear),
        .acc_commit   (pe_acc_commit),
        .req_stall    (pe_req_stall),
        .act_in       (pe_act_in),
        .w_lo_in      (pe_w_lo_in),
        .w_hi_in      (pe_w_hi_in),
        .idx3_in      (pe_idx3_in),
        .c48_in       (active_c48),
        .mult_in      (active_mult),
        .shift_in     (active_sh),
        .lut_wr_en    (silu_lut_wr_en),
        .lut_wr_addr  (silu_lut_wr_addr),
        .lut_wr_data  (silu_lut_wr_data),
        .out_valid    (pe_out_valid),
        .out_beat_idx (pe_out_beat_idx),
        .out_word     (pe_out_word)
    );

    // V3.0 VecPost signals
    logic               vec_res_vld, vec_res_subop, vec_res_relu;
    logic signed [7:0]  vec_res_a_i8   [8];
    logic signed [7:0]  vec_res_b_i8   [8];
    logic signed [15:0] vec_res_b_i16  [8];
    logic signed [15:0] vec_res_ma, vec_res_mb;
    logic [4:0]         vec_res_sh;

    logic               vec_avg_vld, vec_avg_clr, vec_avg_cmt, vec_avg_relu;
    logic signed [15:0] vec_avg_in     [4][8];
    logic signed [15:0] vec_avg_mult;
    logic [4:0]         vec_avg_sh;

    logic               vec_dsp_out_vld, vec_dsp_out_is_avg;
    logic [1:0]         vec_dsp_out_avg_px;
    logic signed [15:0] vec_dsp_out_i16 [8];
    logic signed [7:0]  vec_dsp_out_i8  [8];

    logic               vec_lut16_vld, vec_lut16_relu, vec_lut16_out_vld;
    logic signed [7:0]  vec_lut16_in_a [16];
    logic signed [7:0]  vec_lut16_in_b [16];
    logic signed [7:0]  vec_lut16_out  [16];

    logic               vec_mp_vld, vec_mp_clr, vec_mp_cmt;
    logic signed [7:0]  vec_mp_in      [8][16];
    logic               vec_mp_out_vld;
    logic [1:0]         vec_mp_out_pair;
    logic [127:0]       vec_mp_out_word [2];

    vec_post_unit #(.LANES(16)) u_vec_post (
        .clk             (aclk),
        .rst_n           (vec_rst_n),
        .lut_a_wr_en     (vec_lut_a_wr_en),
        .lut_a_wr_addr   (vec_lut_wr_addr),
        .lut_a_wr_data   (vec_lut_wr_data),
        .lut_b_wr_en     (vec_lut_b_wr_en),
        .lut_b_wr_addr   (vec_lut_wr_addr),
        .lut_b_wr_data   (vec_lut_wr_data),
        .res_vld_in      (vec_res_vld),
        .res_sub_op      (vec_res_subop),
        .res_relu_en     (vec_res_relu),
        .res_a_i8        (vec_res_a_i8),
        .res_b_i8        (vec_res_b_i8),
        .res_b_i16       (vec_res_b_i16),
        .res_mult_a      (vec_res_ma),
        .res_mult_b      (vec_res_mb),
        .res_shift       (vec_res_sh),
        .avg_vld_in      (vec_avg_vld),
        .avg_clr         (vec_avg_clr),
        .avg_cmt         (vec_avg_cmt),
        .avg_relu_en     (vec_avg_relu),
        .avg_in          (vec_avg_in),
        .avg_mult        (vec_avg_mult),
        .avg_shift       (vec_avg_sh),
        .dsp_out_valid   (vec_dsp_out_vld),
        .dsp_out_is_avg  (vec_dsp_out_is_avg),
        .dsp_out_avg_px  (vec_dsp_out_avg_px),
        .dsp_out_i16     (vec_dsp_out_i16),
        .dsp_out_i8      (vec_dsp_out_i8),
        .lut16_vld_in    (vec_lut16_vld),
        .lut16_relu_en   (vec_lut16_relu),
        .lut16_in_a      (vec_lut16_in_a),
        .lut16_in_b      (vec_lut16_in_b),
        .lut16_vld_out   (vec_lut16_out_vld),
        .lut16_out       (vec_lut16_out),
        .mp_vld_in       (vec_mp_vld),
        .mp_clr          (vec_mp_clr),
        .mp_cmt          (vec_mp_cmt),
        .mp_in           (vec_mp_in),
        .mp_out_valid    (vec_mp_out_vld),
        .mp_out_pair_idx (vec_mp_out_pair),
        .mp_out_word     (vec_mp_out_word)
    );

    logic [127:0] vec_lut16_out_word, vec_dsp_i16_word;
    logic [63:0]  vec_dsp_i8_word64;
    always_comb begin
        for (int k = 0; k < 16; k++) vec_lut16_out_word[8*k +: 8] = vec_lut16_out[k];
        for (int k = 0; k < 8; k++) begin
            vec_dsp_i16_word[16*k +: 16] = vec_dsp_out_i16[k];
            vec_dsp_i8_word64[8*k +: 8]  = vec_dsp_out_i8[k];
        end
    end

    // =========================================================================
    // 8. Helper: Adaptive Power-of-2 x-Group Channel Stride (0 DSP!)
    // =========================================================================
    function automatic logic [11:0] calc_x_off(input logic [10:0] x, input logic [7:0] cblks);
        if (cblks <= 8'd2)       calc_x_off = {4'd0, x[10:4], 1'b0};
        else if (cblks <= 8'd4)  calc_x_off = {3'd0, x[10:4], 2'd0};
        else if (cblks <= 8'd8)  calc_x_off = {2'd0, x[10:4], 3'd0};
        else if (cblks <= 8'd16) calc_x_off = {1'b0, x[10:4], 4'd0};
        else                     calc_x_off = {x[10:4], 5'd0};
    endfunction

    // =========================================================================
    // 9. FSM-Din: Zero-Pack (RGB3 / DENSE8Z) + u_din_lut (4 BRAM36) + valid_mask (0.5 BRAM36)
    //             + Hardware Concat (dst_cb_off) + Hardware Upsample2x (2-bank horiz + 2x vert)
    // =========================================================================
    // Independent Din Shadow CSRs
    logic        din_pool, din_lut_en, din_up2x, din_vmask_en;
    logic [1:0]  din_pack_mode;
    logic [11:0] din_base, din_y_start, din_num_rows_dst;
    logic [10:0] din_w, din_rstride;
    logic [7:0]  din_ch_blks, din_dst_ch_blks, din_dst_cb_off;
    logic [13:0] din_tok_base;
    logic [15:0] din_src_row_beats;

    // Stage D0 Packer & AGU State
    logic [10:0] din_x;
    logic [11:0] din_y_cnt;
    logic [7:0]  din_cb;
    logic [11:0] din_row_off;
    logic [13:0] din_px_cnt;
    logic        din_active;

    // PACK_RGB3 192-bit shift gearbox & PACK_DENSE8Z 1-bit toggle
    logic [191:0] rgb_buf;
    logic [4:0]   rgb_cnt;
    logic [15:0]  rgb_row_beats_rcvd;
    logic         d8_phase;
    logic [63:0]  d8_hi_hold;

    // Stage D0 -> D1 -> D2 (matching READ_LATENCY=2 of u_din_lut & u_valid_mask!)
    logic         d0_vld, d1_vld, d2_vld;
    logic         d0_dual, d1_dual, d2_dual;
    logic [3:0]   d0_bk0, d1_bk0, d2_bk0;
    logic [3:0]   d0_bk1, d1_bk1, d2_bk1;
    logic [11:0]  d0_addr, d1_addr, d2_addr;
    logic [127:0] d0_data, d1_data, d2_data;
    logic [13:0]  d0_tok_idx;

    logic         din_wr_en, din_wr_dual;
    logic [3:0]   din_wr_bk0, din_wr_bk1;
    logic [11:0]  din_wr_addr;
    logic [127:0] din_wr_data;
    logic         din_done_pend;

    // u_din_lut: 8 x 256x8b TDP BRAM18 = 4 BRAM36 (READ_LATENCY=2, 16 parallel bytes/cyc!)
    logic [127:0] din_lut_rdata;
    genvar dl;
    generate
        for (dl = 0; dl < 8; dl++) begin : gen_din_lut
            wire [7:0] da_addr = din_lut_wr_en ? din_lut_wr_addr : (d0_data[16*dl +: 8]     ^ 8'h80);
            wire [7:0] db_addr =                                   (d0_data[16*dl + 8 +: 8] ^ 8'h80);
            logic [7:0] dq_a, dq_b;

            xpm_memory_tdpram #(
                .ADDR_WIDTH_A        (8),
                .ADDR_WIDTH_B        (8),
                .BYTE_WRITE_WIDTH_A  (8),
                .BYTE_WRITE_WIDTH_B  (8),
                .CLOCKING_MODE       ("common_clock"),
                .ECC_MODE            ("no_ecc"),
                .MEMORY_OPTIMIZATION ("true"),
                .MEMORY_PRIMITIVE    ("block"),
                .MEMORY_SIZE         (2048), // 256 x 8b = 1 RAMB18E2 (0.5 BRAM36)
                .READ_DATA_WIDTH_A   (8),
                .READ_DATA_WIDTH_B   (8),
                .READ_LATENCY_A      (2),
                .READ_LATENCY_B      (2),
                .WRITE_DATA_WIDTH_A  (8),
                .WRITE_DATA_WIDTH_B  (8),
                .WRITE_MODE_A        ("read_first"),
                .WRITE_MODE_B        ("read_first")
            ) u_din_lut_bram (
                .clka(aclk), .clkb(aclk), .rsta(1'b0), .rstb(1'b0),
                .ena(1'b1), .enb(1'b1), .regcea(1'b1), .regceb(1'b1),
                .wea(din_lut_wr_en), .web(1'b0),
                .addra(da_addr), .addrb(db_addr),
                .dina(din_lut_wr_data), .dinb(8'd0),
                .douta(dq_a), .doutb(dq_b),
                .injectdbiterra(1'b0), .injectsbiterra(1'b0),
                .injectdbiterrb(1'b0), .injectsbiterrb(1'b0),
                .dbiterra(), .sbiterra(), .dbiterrb(), .sbiterrb(), .sleep(1'b0)
            );
            assign din_lut_rdata[16*dl +: 8]     = dq_a;
            assign din_lut_rdata[16*dl + 8 +: 8] = dq_b;
        end
    endgenerate

    // u_valid_mask: 512 x 32b write / 16384 x 1b read = 1 RAMB18E2 (0.5 BRAM36, READ_LATENCY_B=2!)
    logic [0:0] vmask_rdata;
    xpm_memory_sdpram #(
        .ADDR_WIDTH_A        (9),
        .ADDR_WIDTH_B        (14),
        .BYTE_WRITE_WIDTH_A  (32),
        .CASCADE_HEIGHT      (1),
        .CLOCKING_MODE       ("common_clock"),
        .ECC_MODE            ("no_ecc"),
        .MEMORY_OPTIMIZATION ("true"),
        .MEMORY_PRIMITIVE    ("block"),
        .MEMORY_SIZE         (16384), // 1 RAMB18E2 = 0.5 BRAM36
        .READ_DATA_WIDTH_B   (1),
        .READ_LATENCY_B      (2),
        .WRITE_DATA_WIDTH_A  (32),
        .WRITE_MODE_B        ("read_first")
    ) u_valid_mask_bram (
        .clka(aclk), .clkb(aclk), .rstb(1'b0),
        .ena(vmask_wr_en), .wea(vmask_wr_en), .addra(vmask_wr_addr), .dina(vmask_wr_data),
        .enb(1'b1), .regceb(1'b1), .addrb(d0_tok_idx), .doutb(vmask_rdata),
        .injectdbiterra(1'b0), .injectsbiterra(1'b0), .dbiterrb(), .sbiterrb(), .sleep(1'b0)
    );

    // HP1 Ready logic per pack mode
    wire rgb_can_load = (rgb_cnt <= 5'd8) && (rgb_row_beats_rcvd < din_src_row_beats);
    assign din_axi_tready = !din_active ? 1'b0 :
                            (din_pack_mode == V3_PACK_RGB3)    ? rgb_can_load :
                            (din_pack_mode == V3_PACK_DENSE8Z) ? (!d8_phase) : 1'b1;

    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            din_busy          <= 1'b0; din_done <= 1'b0; din_done_pend <= 1'b0;
            din_active        <= 1'b0;
            din_pool          <= 1'b0; din_pack_mode <= V3_PACK_RAW;
            din_lut_en        <= 1'b0; din_up2x <= 1'b0; din_vmask_en <= 1'b0;
            din_base          <= 12'd0; din_w <= 11'd0; din_ch_blks <= 8'd1;
            din_rstride       <= 11'd2; din_dst_ch_blks <= 8'd1; din_dst_cb_off <= 8'd0;
            din_num_rows_dst  <= 12'd0; din_y_start <= 12'd0; din_tok_base <= 14'd0;
            din_src_row_beats <= 16'd0;
            din_x             <= 11'd0; din_y_cnt <= 12'd0; din_cb <= 8'd0;
            din_row_off       <= 12'd0; din_px_cnt <= 14'd0;
            rgb_buf           <= 192'd0; rgb_cnt <= 5'd0; rgb_row_beats_rcvd <= 16'd0;
            d8_phase          <= 1'b0; d8_hi_hold <= 64'd0;
            din_axi_start     <= 1'b0; din_axi_addr <= 40'd0;
            din_axi_row_beats <= 20'd0; din_axi_row_stride <= 16'd0;
            din_axi_num_rows  <= 12'd0; din_axi_up2x_v <= 1'b0;
            d0_vld <= 1'b0; d1_vld <= 1'b0; d2_vld <= 1'b0;
            d0_dual <= 1'b0; d1_dual <= 1'b0; d2_dual <= 1'b0;
            d0_bk0 <= 4'd0; d1_bk0 <= 4'd0; d2_bk0 <= 4'd0;
            d0_bk1 <= 4'd0; d1_bk1 <= 4'd0; d2_bk1 <= 4'd0;
            d0_addr <= 12'd0; d1_addr <= 12'd0; d2_addr <= 12'd0;
            d0_data <= 128'd0; d1_data <= 128'd0; d2_data <= 128'd0;
            d0_tok_idx <= 14'd0;
            din_wr_en <= 1'b0; din_wr_dual <= 1'b0;
            din_wr_bk0 <= 4'd0; din_wr_bk1 <= 4'd0;
            din_wr_addr <= 12'd0; din_wr_data <= 128'd0;
        end else begin
            din_axi_start <= 1'b0;
            d0_vld        <= 1'b0;
            din_wr_en     <= 1'b0;

            // Advance D0 -> D1 -> D2 pipeline
            d1_vld  <= d0_vld;  d2_vld  <= d1_vld;
            d1_dual <= d0_dual; d2_dual <= d1_dual;
            d1_bk0  <= d0_bk0;  d2_bk0  <= d1_bk0;
            d1_bk1  <= d0_bk1;  d2_bk1  <= d1_bk1;
            d1_addr <= d0_addr; d2_addr <= d1_addr;
            d1_data <= d0_data; d2_data <= d1_data;

            // Stage D3: Apply LUT + Post-LUT Zero-Masking + ValidMask -> URAM Write Drive!
            if (d2_vld) begin
                logic [127:0] sel_d, masked_d;
                sel_d = din_lut_en ? din_lut_rdata : d2_data;
                if (din_vmask_en && !vmask_rdata[0]) begin
                    masked_d = 128'd0;
                end else if (din_pack_mode == V3_PACK_RGB3) begin
                    masked_d = {104'd0, sel_d[23:0]};
                end else if (din_pack_mode == V3_PACK_DENSE8Z) begin
                    masked_d = {64'd0, sel_d[63:0]};
                end else begin
                    masked_d = sel_d;
                end
                din_wr_en   <= 1'b1;
                din_wr_dual <= d2_dual;
                din_wr_bk0  <= d2_bk0;
                din_wr_bk1  <= d2_bk1;
                din_wr_addr <= d2_addr;
                din_wr_data <= masked_d;
            end

            if (!din_busy) begin
                if (cmd_fire_din) begin
                    logic [7:0]  cb_src, cb_dst;
                    logic [11:0] nrows_src;
                    logic        u2x;
                    cb_src    = (cw3[30:23] == 8'd0) ? 8'd1 : cw3[30:23];
                    cb_dst    = (cw4[18:11] == 8'd0) ? cb_src : cw4[18:11];
                    nrows_src = cw5[11:0];
                    u2x       = cw0[14];

                    din_busy          <= 1'b1; din_done <= 1'b0; din_done_pend <= 1'b0;
                    din_active        <= 1'b1;
                    din_pool          <= cw0[10];
                    din_pack_mode     <= cw0[12:11];
                    din_lut_en        <= cw0[13];
                    din_up2x          <= u2x;
                    din_vmask_en      <= cw0[15];
                    din_base          <= cw3[11:0];
                    din_w             <= cw3[22:12];
                    din_ch_blks       <= cb_src;
                    din_rstride       <= cw4[10:0];
                    din_dst_ch_blks   <= cb_dst;
                    din_dst_cb_off    <= cw4[26:19];
                    din_num_rows_dst  <= u2x ? {nrows_src[10:0], 1'b0} : nrows_src;
                    din_y_start       <= cw5[23:12];
                    din_tok_base      <= cw6[13:0];
                    din_src_row_beats <= cw2[31:16];
                    din_x             <= 11'd0; din_y_cnt <= 12'd0; din_cb <= 8'd0;
                    din_row_off       <= 12'd0; din_px_cnt <= 14'd0;
                    rgb_cnt           <= 5'd0; rgb_row_beats_rcvd <= 16'd0;
                    d8_phase          <= 1'b0;

                    din_axi_start      <= 1'b1;
                    din_axi_addr       <= reg_base[cw0[9:8]] + {8'd0, cw1[27:0], 4'b0000};
                    din_axi_row_beats  <= {4'd0, cw2[31:16]};
                    din_axi_row_stride <= cw2[15:0];
                    din_axi_num_rows   <= nrows_src;
                    din_axi_up2x_v     <= u2x;
                end else if (pulse_start_din && !quiesce_req) begin
                    logic [7:0] cb_m;
                    cb_m = (reg_din_cfg[31:24] == 8'd0) ? 8'd1 : reg_din_cfg[31:24];
                    din_busy          <= 1'b1; din_done <= 1'b0; din_done_pend <= 1'b0;
                    din_active        <= 1'b1;
                    din_pool          <= reg_din_cfg[0];
                    din_pack_mode     <= V3_PACK_RAW;
                    din_lut_en        <= 1'b0; din_up2x <= 1'b0; din_vmask_en <= 1'b0;
                    din_base          <= reg_din_cfg[12:1];
                    din_w             <= reg_din_cfg[23:13];
                    din_ch_blks       <= cb_m;
                    din_rstride       <= reg_c_vscale[31:21];
                    din_dst_ch_blks   <= cb_m;
                    din_dst_cb_off    <= 8'd0;
                    din_num_rows_dst  <= 12'hFFF; // stops on tlast / total_beats
                    din_y_start       <= {4'd0, reg_din_beats[23:16]};
                    din_tok_base      <= 14'd0;
                    din_src_row_beats <= reg_din_beats[15:0];
                    din_x             <= 11'd0; din_y_cnt <= 12'd0; din_cb <= 8'd0;
                    din_row_off       <= 12'd0; din_px_cnt <= 14'd0;
                    rgb_cnt           <= 5'd0; rgb_row_beats_rcvd <= 16'd0;
                    d8_phase          <= 1'b0;

                    din_axi_start      <= 1'b1;
                    din_axi_addr       <= {reg_cmd_load_addr_hi[7:0], reg_cmd_load_addr_lo};
                    din_axi_row_beats  <= {4'd0, reg_din_beats[15:0]};
                    din_axi_row_stride <= 16'd0;
                    din_axi_num_rows   <= 12'd1;
                    din_axi_up2x_v     <= 1'b0;
                end
            end else if (din_active) begin
                logic         emit_beat;
                logic [127:0] emit_data;
                logic         row_just_ended;
                emit_beat      = 1'b0;
                emit_data      = 128'd0;
                row_just_ended = 1'b0;

                if (din_pack_mode == V3_PACK_RGB3) begin
                    logic         do_load, do_pop;
                    logic [191:0] nxt_buf;
                    logic [4:0]   nxt_cnt;
                    do_load = din_axi_tvalid && din_axi_tready;
                    do_pop  = (rgb_cnt >= 5'd3);
                    nxt_buf = rgb_buf;
                    nxt_cnt = rgb_cnt;

                    if (do_pop) begin
                        emit_beat = 1'b1;
                        emit_data = {104'd0, rgb_buf[23:0]};
                        nxt_buf   = {24'd0, rgb_buf[191:24]};
                        nxt_cnt   = nxt_cnt - 5'd3;
                    end
                    if (do_load) begin
                        // Place 16 incoming bytes right after current valid bytes
                        nxt_buf = nxt_buf | ({64'd0, din_axi_tdata} << {nxt_cnt, 3'b000});
                        nxt_cnt = nxt_cnt + 5'd16;
                        rgb_row_beats_rcvd <= rgb_row_beats_rcvd + 16'd1;
                    end

                    // Reset any tail row padding once final pixel of row pops
                    if (do_pop && (din_x + 11'd1 >= din_w)) begin
                        row_just_ended = 1'b1;
                        if ((rgb_row_beats_rcvd + {15'd0, do_load}) >= din_src_row_beats) begin
                            nxt_buf            = 192'd0;
                            nxt_cnt            = 5'd0;
                            rgb_row_beats_rcvd <= 16'd0;
                        end
                    end
                    rgb_buf <= nxt_buf;
                    rgb_cnt <= nxt_cnt;
                end else if (din_pack_mode == V3_PACK_DENSE8Z) begin
                    if (!d8_phase && din_axi_tvalid) begin
                        emit_beat  = 1'b1;
                        emit_data  = {64'd0, din_axi_tdata[63:0]};
                        d8_hi_hold <= din_axi_tdata[127:64];
                        d8_phase   <= 1'b1;
                    end else if (d8_phase) begin
                        emit_beat  = 1'b1;
                        emit_data  = {64'd0, d8_hi_hold};
                        d8_phase   <= 1'b0;
                    end
                end else begin
                    // PACK_RAW
                    if (din_axi_tvalid) begin
                        emit_beat = 1'b1;
                        emit_data = din_axi_tdata;
                    end
                end

                if (emit_beat) begin
                    logic [11:0] y_abs;
                    logic [10:0] x_eff;
                    logic [3:0]  bk0, bk1;
                    y_abs = din_y_start + din_y_cnt;
                    x_eff = din_up2x ? {din_x[9:0], 1'b0} : din_x;
                    bk0   = x_eff[3:0] ^ {3'b000, y_abs[1]};
                    bk1   = {x_eff[3:1], 1'b1} ^ {3'b000, y_abs[1]};

                    d0_vld     <= 1'b1;
                    d0_dual    <= din_up2x;
                    d0_bk0     <= bk0;
                    d0_bk1     <= bk1;
                    d0_addr    <= din_base + din_row_off + calc_x_off(x_eff, din_dst_ch_blks)
                                  + {4'd0, din_dst_cb_off} + {4'd0, din_cb};
                    d0_data    <= emit_data;
                    d0_tok_idx <= din_tok_base + din_px_cnt;

                    if (din_cb + 8'd1 >= din_ch_blks) begin
                        din_cb     <= 8'd0;
                        din_px_cnt <= din_px_cnt + 14'd1;
                        if (din_x + 11'd1 >= din_w) begin
                            din_x       <= 11'd0;
                            din_y_cnt   <= din_y_cnt + 12'd1;
                            din_row_off <= din_row_off + {1'b0, din_rstride};
                            if (din_y_cnt + 12'd1 >= din_num_rows_dst) begin
                                din_active    <= 1'b0;
                                din_done_pend <= 1'b1;
                            end
                        end else begin
                            din_x <= din_x + 11'd1;
                        end
                    end else begin
                        din_cb <= din_cb + 8'd1;
                    end

                    // Manual mode terminates cleanly on AXI tlast
                    if (din_num_rows_dst == 12'hFFF && din_axi_tlast && din_pack_mode == V3_PACK_RAW) begin
                        din_active    <= 1'b0;
                        din_done_pend <= 1'b1;
                    end
                end
            end else if (din_done_pend) begin
                // Drain D0..D2 + 1-cycle local URAM write FF commit + HP1 AXI idle
                if (!d0_vld && !d1_vld && !d2_vld && !din_wr_en && !din_axi_busy) begin
                    din_done_pend <= 1'b0;
                    din_busy      <= 1'b0;
                    din_done      <= 1'b1;
                end
            end
        end
    end

    // =========================================================================
    // 10. FSM-Dout: 2D Strided URAM->HP2 Egress + 120-LUT 20-Class INT16 ArgMax20
    // =========================================================================
    // Independent Dout Shadow CSRs
    logic        dout_pool, dout_argmax_en;
    logic [11:0] dout_base, dout_y_start;
    logic [10:0] dout_w, dout_rstride;
    logic [7:0]  dout_ch_blks;
    logic [19:0] dout_tot, dout_cnt;
    logic [10:0] dout_x;
    logic [11:0] dout_y_cnt;
    logic [7:0]  dout_cb;
    logic [11:0] dout_row_off;

    logic        dout_rd_en;
    logic [3:0]  dout_rd_bank;
    logic [11:0] dout_rd_addr;

    // 4-stage URAM read alignment (registered dout_rd_en + READ_LATENCY_B=2 + pool mux FF)
    logic         dout_v1, dout_v2, dout_v3, dout_v4;
    logic         dout_l1, dout_l2, dout_l3, dout_l4;
    logic [3:0]   dout_bk1, dout_bk2, dout_bk3;
    logic         dout_p1, dout_p2, dout_p3, dout_p4;
    logic [127:0] dout_p0_mux, dout_p1_mux;

    // 120-LUT 20-Class INT16 ArgMax20 Reducer (2-stage registered -> clean 250 MHz!)
    // Exact enc_score_head URAM order per token:
    //   beat_mod4==0: ch 0..7   | beat_mod4==1: ch 16..19 (lower 4 INT16)
    //   beat_mod4==2: ch 8..15  | beat_mod4==3: ch 24..31 (ignored -> emit token)
    // Tie-break: strictly smaller class ID wins!
    logic [1:0]         am_in_mod4, am_d5_mod4, am_tok_mod4;
    logic               am_v5;
    logic signed [15:0] am_d5_sc, am_best_sc;
    logic [7:0]         am_d5_cls, am_best_cls;
    logic [127:0]       am_pack_word;

    assign dout_all_pushed = dout_busy && (dout_cnt >= dout_tot)
                             && !dout_v1 && !dout_v2 && !dout_v3 && !dout_v4 && !am_v5 && !out_fifo_wr;

    // Forward-declared c_dst_rstride for legacy manual Dout fallback
    logic [10:0] c_dst_rstride;

    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            dout_busy          <= 1'b0; dout_done <= 1'b0;
            dout_pool          <= 1'b0; dout_argmax_en <= 1'b0;
            dout_base          <= 12'd0; dout_w <= 11'd0; dout_ch_blks <= 8'd1;
            dout_rstride       <= 11'd2; dout_tot <= 20'd0; dout_cnt <= 20'd0;
            dout_x             <= 11'd0; dout_y_cnt <= 12'd0; dout_y_start <= 12'd0;
            dout_cb            <= 8'd0; dout_row_off <= 12'd0;
            dout_rd_en         <= 1'b0; dout_rd_bank <= 4'd0; dout_rd_addr <= 12'd0;
            dout_v1 <= 1'b0; dout_v2 <= 1'b0; dout_v3 <= 1'b0; dout_v4 <= 1'b0;
            dout_l1 <= 1'b0; dout_l2 <= 1'b0; dout_l3 <= 1'b0; dout_l4 <= 1'b0;
            dout_bk1 <= 4'd0; dout_bk2 <= 4'd0; dout_bk3 <= 4'd0;
            dout_p1 <= 1'b0; dout_p2 <= 1'b0; dout_p3 <= 1'b0; dout_p4 <= 1'b0;
            dout_p0_mux <= 128'd0; dout_p1_mux <= 128'd0;
            am_in_mod4 <= 2'd0; am_d5_mod4 <= 2'd0; am_tok_mod4 <= 2'd0;
            am_v5 <= 1'b0; am_d5_sc <= -16'sd32768; am_best_sc <= -16'sd32768;
            am_d5_cls <= 8'd0; am_best_cls <= 8'd0; am_pack_word <= 128'd0;
            out_fifo_wr <= 1'b0; out_fifo_din <= 129'd0;
            dout_axi_start      <= 1'b0; dout_axi_addr <= 40'd0;
            dout_axi_row_beats  <= 20'd0; dout_axi_row_stride <= 16'd0;
            dout_axi_num_rows   <= 12'd0;
        end else begin
            dout_rd_en     <= 1'b0;
            out_fifo_wr    <= 1'b0;
            dout_axi_start <= 1'b0;
            am_v5          <= 1'b0;

            dout_v4  <= dout_v3;  dout_v3  <= dout_v2;  dout_v2  <= dout_v1;  dout_v1  <= 1'b0;
            dout_l4  <= dout_l3;  dout_l3  <= dout_l2;  dout_l2  <= dout_l1;  dout_l1  <= 1'b0;
            dout_bk3 <= dout_bk2; dout_bk2 <= dout_bk1;
            dout_p4  <= dout_p3;  dout_p3  <= dout_p2;  dout_p2  <= dout_p1;
            dout_p0_mux <= p0_rdata[dout_bk3];
            dout_p1_mux <= p1_rdata[dout_bk3];

            if (!dout_busy) begin
                if (cmd_fire_dout) begin
                    logic [19:0] tot_b;
                    logic        am_en;
                    tot_b = cw6[19:0];
                    am_en = cw0[11];

                    dout_busy      <= 1'b1; dout_done <= 1'b0;
                    dout_pool      <= cw0[10];
                    dout_argmax_en <= am_en;
                    dout_base      <= cw3[11:0];
                    dout_w         <= cw3[22:12];
                    dout_ch_blks   <= (cw3[30:23] == 8'd0) ? 8'd1 : cw3[30:23];
                    dout_rstride   <= cw4[10:0];
                    dout_tot       <= tot_b;
                    dout_cnt       <= 20'd0;
                    dout_x         <= 11'd0; dout_y_cnt <= 12'd0; dout_y_start <= cw5[23:12];
                    dout_cb        <= 8'd0; dout_row_off <= 12'd0;
                    am_in_mod4     <= 2'd0; am_tok_mod4 <= 2'd0;

                    dout_axi_start      <= 1'b1;
                    dout_axi_addr       <= reg_base[cw0[9:8]] + {8'd0, cw1[27:0], 4'b0000};
                    dout_axi_row_beats  <= am_en ? {4'd0, tot_b[19:4]} : {4'd0, cw2[31:16]};
                    dout_axi_row_stride <= am_en ? 16'd0 : cw2[15:0];
                    dout_axi_num_rows   <= am_en ? 12'd1 : cw5[11:0];
                end else if (pulse_start_dout && !quiesce_req) begin
                    dout_busy      <= 1'b1; dout_done <= 1'b0;
                    dout_pool      <= reg_dout_cfg[0];
                    dout_argmax_en <= 1'b0;
                    dout_base      <= reg_dout_cfg[12:1];
                    dout_w         <= reg_dout_cfg[23:13];
                    dout_ch_blks   <= (reg_dout_cfg[31:24] == 8'd0) ? 8'd1 : reg_dout_cfg[31:24];
                    dout_rstride   <= c_dst_rstride;
                    dout_tot       <= {4'd0, reg_dout_beats[15:0]};
                    dout_cnt       <= 20'd0;
                    dout_x         <= 11'd0; dout_y_cnt <= 12'd0; dout_y_start <= {4'd0, reg_dout_beats[23:16]};
                    dout_cb        <= 8'd0; dout_row_off <= 12'd0;
                    am_in_mod4     <= 2'd0; am_tok_mod4 <= 2'd0;

                    dout_axi_start      <= 1'b1;
                    dout_axi_addr       <= {reg_man_dout_addr_hi[7:0], reg_man_dout_addr_lo};
                    dout_axi_row_beats  <= {4'd0, reg_dout_beats[15:0]};
                    dout_axi_row_stride <= 16'd0;
                    dout_axi_num_rows   <= 12'd1;
                end
            end else begin
                if (!out_fifo_prog_full && (dout_cnt < dout_tot)) begin
                    logic [11:0] y_abs;
                    y_abs        = dout_y_start + dout_y_cnt;
                    dout_rd_en   <= 1'b1;
                    dout_rd_bank <= dout_x[3:0] ^ {3'b000, y_abs[1]};
                    dout_rd_addr <= dout_base + dout_row_off + calc_x_off(dout_x, dout_ch_blks) + {4'd0, dout_cb};
                    dout_v1      <= 1'b1;
                    dout_l1      <= (dout_cnt + 20'd1 >= dout_tot);
                    dout_bk1     <= dout_x[3:0] ^ {3'b000, y_abs[1]};
                    dout_p1      <= dout_pool;
                    dout_cnt     <= dout_cnt + 20'd1;

                    if (dout_cb + 8'd1 >= dout_ch_blks) begin
                        dout_cb <= 8'd0;
                        if (dout_x + 11'd1 >= dout_w) begin
                            dout_x       <= 11'd0;
                            dout_y_cnt   <= dout_y_cnt + 12'd1;
                            dout_row_off <= dout_row_off + {1'b0, dout_rstride};
                        end else begin
                            dout_x <= dout_x + 11'd1;
                        end
                    end else begin
                        dout_cb <= dout_cb + 8'd1;
                    end
                end

                // Output data path: Normal pass-through OR ArgMax20 2-stage reducer
                if (dout_v4) begin
                    logic [127:0] d_word;
                    d_word = dout_p4 ? dout_p1_mux : dout_p0_mux;
                    if (!dout_argmax_en) begin
                        out_fifo_wr  <= 1'b1;
                        out_fifo_din <= {dout_l4, d_word};
                    end else begin
                        // Stage 1: Binary tree max over 8 (or 4) signed INT16 lanes in ascending order!
                        logic signed [15:0] s0, s1, s2, s3, s4, s5, s6, s7;
                        logic signed [15:0] m01, m23, m45, m67, m03, m47, m_all;
                        logic [2:0]         i01, i23, i45, i67, i03, i47, i_all;
                        logic [7:0]         cls_base;
                        s0 = $signed(d_word[15:0]);    s1 = $signed(d_word[31:16]);
                        s2 = $signed(d_word[47:32]);   s3 = $signed(d_word[63:48]);
                        s4 = $signed(d_word[79:64]);   s5 = $signed(d_word[95:80]);
                        s6 = $signed(d_word[111:96]);  s7 = $signed(d_word[127:112]);
                        // Strict '>' guarantees smaller index wins on ties!
                        if (s1 > s0) begin m01 = s1; i01 = 3'd1; end else begin m01 = s0; i01 = 3'd0; end
                        if (s3 > s2) begin m23 = s3; i23 = 3'd3; end else begin m23 = s2; i23 = 3'd2; end
                        if (s5 > s4) begin m45 = s5; i45 = 3'd5; end else begin m45 = s4; i45 = 3'd4; end
                        if (s7 > s6) begin m67 = s7; i67 = 3'd7; end else begin m67 = s6; i67 = 3'd6; end
                        if (m23 > m01) begin m03 = m23; i03 = i23; end else begin m03 = m01; i03 = i01; end
                        if (m67 > m45) begin m47 = m67; i47 = i67; end else begin m47 = m45; i47 = i45; end
                        if (am_in_mod4 == 2'd1) begin
                            // Beat 1: ONLY ch 16..19 (lanes 0..3)!
                            m_all    = m03;
                            i_all    = i03;
                            cls_base = 8'd16;
                        end else begin
                            if (m47 > m03) begin m_all = m47; i_all = i47; end else begin m_all = m03; i_all = i03; end
                            cls_base = (am_in_mod4 == 2'd0) ? 8'd0 : 8'd8;
                        end
                        am_v5      <= 1'b1;
                        am_d5_mod4 <= am_in_mod4;
                        am_d5_sc   <= m_all;
                        am_d5_cls  <= cls_base + {5'd0, i_all};
                        am_in_mod4 <= am_in_mod4 + 2'd1;
                    end
                end

                // Stage 2 of ArgMax20: merge across beats 0/1/2 with exact smaller-cls tie-break, pack 4 tokens/128b!
                if (am_v5) begin
                    if (am_d5_mod4 == 2'd0) begin
                        am_best_sc  <= am_d5_sc;
                        am_best_cls <= am_d5_cls;
                    end else if (am_d5_mod4 == 2'd1 || am_d5_mod4 == 2'd2) begin
                        if ((am_d5_sc > am_best_sc) || ((am_d5_sc == am_best_sc) && (am_d5_cls < am_best_cls))) begin
                            am_best_sc  <= am_d5_sc;
                            am_best_cls <= am_d5_cls;
                        end
                    end else begin
                        // Beat 3: commit finished token into 4-lane 128-bit output packet!
                        logic [31:0] tok_pack;
                        tok_pack = {8'd0, am_best_cls, am_best_sc};
                        if (am_tok_mod4 == 2'd3) begin
                            out_fifo_wr  <= 1'b1;
                            out_fifo_din <= {1'b0, tok_pack, am_pack_word[95:0]};
                            am_tok_mod4  <= 2'd0;
                        end else begin
                            am_pack_word[32*am_tok_mod4 +: 32] <= tok_pack;
                            am_tok_mod4 <= am_tok_mod4 + 2'd1;
                        end
                    end
                end

                // Strict BVALID completion: dout_done ONLY when all pushed + FIFO empty + u_axi_dout (b_inflight==0)!
                if (dout_all_pushed && (out_fifo_lvl == 10'd0) && out_fifo_empty && !dout_axi_busy && !dout_axi_start) begin
                    dout_busy <= 1'b0;
                    dout_done <= 1'b1;
                end
            end
        end
    end

    // =========================================================================
    // 11. FSM-C: Compute Engine (Independent Shadow CSRs + 6 V3.0 Op Modes!)
    // =========================================================================
    typedef enum logic [2:0] {
        C_IDLE      = 3'd0,
        C_LOAD_PRM  = 3'd1,
        C_RUN_PE    = 3'd2,
        C_DRAIN_PE  = 3'd3,
        C_RUN_VEC   = 3'd4,
        C_DRAIN_VEC = 3'd5
    } c_state_t;

    c_state_t c_state;
    assign c_busy = (c_state != C_IDLE);

    // Independent Compute Shadow CSRs
    logic [31:0] sc_mode, sc_ohw, sc_ihw, sc_bases, sc_pbase, sc_vscale, sc_dst_cfg;
    logic        sc_dense_packed, sc_vec_relu, sc_en_wr_i16, sc_en_wr_i8;
    logic [11:0] sc_src_b_base;

    wire [2:0]   c_op         = sc_mode[2:0];
    wire [1:0]   c_actm       = sc_mode[4:3];
    wire         c_i16        = sc_mode[5];
    wire         c_src_pool   = sc_mode[6];
    wire         c_dst_pool   = sc_mode[7];
    wire         c_subop      = sc_mode[9];
    wire         c_stride2    = sc_mode[10];
    wire         c_pad_en     = sc_mode[11];
    wire [1:0]   c_kh_mode    = sc_mode[13:12];
    wire         c_pad_y_dis  = sc_mode[15];
    wire         c_pad_y      = c_pad_en && !c_pad_y_dis;

    wire [11:0]  c_oh         = sc_ohw[11:0];
    wire [11:0]  c_ow         = sc_ohw[23:12];
    wire [7:0]   c_ymask      = (sc_ohw[31:24] == 8'd0) ? 8'hFF : sc_ohw[31:24];
    wire [11:0]  c_ih         = sc_ihw[11:0];
    wire [11:0]  c_iw         = sc_ihw[23:12];
    wire [7:0]   c_ic_blks    = (sc_ihw[31:24] == 8'd0) ? 8'd1 : sc_ihw[31:24];
    wire [10:0]  c_src_rstride= sc_vscale[31:21];

    assign c_dst_rstride      = (sc_dst_cfg[10:0] == 11'd0) ? c_src_rstride : sc_dst_cfg[10:0];
    wire [7:0]   c_dst_ch_blks= (sc_dst_cfg[18:11] == 8'd0) ? ((c_op <= 3'd1) ? 8'd2 : c_ic_blks) : sc_dst_cfg[18:11];
    wire [7:0]   c_dst_cb_off = (c_op == V3_COP_VEC_RES_DUAL) ? 8'd0 : sc_dst_cfg[26:19];
    wire [11:0]  c_dst_base_i8= sc_dst_cfg[23:12];

    assign c_w_bank      = sc_mode[8];
    assign pe_sparse_en  = (c_op == V3_COP_PE_SP24);
    assign pe_act_mode   = c_actm;
    assign pe_out_i16_en = c_i16;

    // Param preload counters
    logic [5:0] prm_rd_cnt;
    logic       prm_v1, prm_v2, prm_v3;
    logic [4:0] prm_idx1, prm_idx2, prm_idx3;

    // 2D AGU Incremental Counters
    logic [11:0] oy_cnt, ox_cnt;
    logic [2:0]  kh_cnt, kw_cnt, k_max;
    logic [7:0]  ic_cnt;
    logic        res_half_cnt;
    logic [8:0]  w_row_cnt;
    logic [19:0] exp_out_beats, got_out_beats;
    logic [11:0] wb_x_cnt, wb_y_cnt, wb_row_off, wb_i8_row_off;
    logic [7:0]  wb_cb_cnt;
    logic        wb_half_cnt;
    logic [11:0] src_row_m1, src_row_off, src_row_p1, src_row_p2, src_b_row_off;
    logic [3:0]  tile_cyc_cnt, tile_wait_cnt;

    // 64b->128b odd/even assembly registers (RES_DUAL 1px + AVG_I16 4px)
    logic [63:0] res_i8_lo64;
    logic [63:0] avg_i8_lo64 [4];

    // Stage-0 AGU pipeline registers (shared across PE / 8-px MaxPool / 4-px AvgPool!)
    logic        agu_v0, agu_clr0, agu_cmt0, agu_dhi0;
    logic [2:0]  agu_op0;
    logic [8:0]  agu_wrow0;
    logic [3:0]  agu_bk0   [PP_LOG];
    logic        agu_oob0  [PP_LOG];
    logic [11:0] agu_addr0 [PP_LOG];

    // Stage-0 Dual-Pool AGU pipeline registers (for VEC_LUT16 & VEC_RES_DUAL: independent Pool A & Pool B addrs!)
    logic        dual_v0, dual_half0;
    logic [2:0]  dual_op0;
    logic [3:0]  dual_bk0;
    logic [11:0] dual_addr_a0, dual_addr_b0;

    // Stage-0 Writeback pipeline registers (PE / MaxPool 2-px OR Vec 1-px OR RES_DUAL dual-pool!)
    logic         wb_v0, wb_v1, wb_v2;
    logic         wb_is_pair0;  // 1: 2-px write to c_dst_pool; 0: dual-pool single-px write
    logic         wb_en0   [PP_PAIRS];
    logic [3:0]   wb_bk0   [PP_PAIRS];
    logic [11:0]  wb_addr0 [PP_PAIRS];
    logic [127:0] wb_data0 [PP_PAIRS];
    // Secondary pool write (for RES_DUAL simultaneous Pool0 i16 + Pool1 i8!)
    logic         wb_sec_en0;
    logic [3:0]   wb_sec_bk0;
    logic [11:0]  wb_sec_addr0;
    logic [127:0] wb_sec_data0;

    // Staggered weight/index read address pipeline
    logic [8:0] w_raddr_g0, w_raddr_d1, w_raddr_d2, w_raddr_d3;
    always_comb begin
        wbuf_raddr_g[0] = w_raddr_g0;
        wbuf_raddr_g[1] = w_raddr_d1;
        wbuf_raddr_g[2] = w_raddr_d2;
        wbuf_raddr_g[3] = w_raddr_d3;
        ibuf_raddr_g[0] = w_raddr_g0;
        ibuf_raddr_g[1] = w_raddr_d1;
        ibuf_raddr_g[2] = w_raddr_d2;
        ibuf_raddr_g[3] = w_raddr_d3;
    end

    // 0-DSP 2-cycle pipelined exp_out_beats calculator (STRICTLY (* use_dsp = "no" *) -> 0 DSP inferred!)
    logic [11:0] exp_w_tiles;
    logic [11:0] exp_h_rows;
    logic [7:0]  exp_c_mult;
    logic        exp_calc_d1, exp_calc_d2;
    (* use_dsp = "no" *) logic [19:0] exp_prod_d1;
    (* use_dsp = "no" *) logic [19:0] exp_prod_d2;
    assign exp_prod_d2 = exp_prod_d1 * {12'd0, exp_c_mult};

    // 4-cycle URAM read alignment pipeline (rd_v1..rd_v4)
    logic         rd_v1, rd_v2, rd_v3, rd_v4;
    logic         rd_clr1, rd_clr2, rd_clr3, rd_clr4;
    logic         rd_cmt1, rd_cmt2, rd_cmt3, rd_cmt4;
    logic         rd_dhi1, rd_dhi2, rd_dhi3, rd_dhi4;
    logic [2:0]   rd_op1, rd_op2, rd_op3, rd_op4;
    logic [3:0]   rd_bank_map1 [PP_LOG], rd_bank_map2 [PP_LOG], rd_bank_map3 [PP_LOG];
    logic         rd_pad_zero1 [PP_LOG], rd_pad_zero2 [PP_LOG], rd_pad_zero3 [PP_LOG], rd_pad_zero4 [PP_LOG];
    logic [127:0] uram_mux_s4  [PP_LOG];
    logic [127:0] vec_a_s4, vec_b_s4;

    // Separate Pool 0 and Pool 1 read/write requests from FSM-C (allows simultaneous dual-pool ops!)
    logic         c_rd_p0_en   [16], c_rd_p1_en   [16];
    logic [11:0]  c_rd_p0_addr [16], c_rd_p1_addr [16];
    logic         c_wr_p0_en   [16], c_wr_p1_en   [16];
    logic [11:0]  c_wr_p0_addr [16], c_wr_p1_addr [16];
    logic [127:0] c_wr_p0_data [16], c_wr_p1_data [16];

    // Hardware URAM Conflict Detector & 4-Way Bank Arbitrator
    logic uram_conflict_now;
    always_comb begin
        uram_conflict_now = 1'b0;
        for (int b = 0; b < 16; b++) begin
            logic din_hit_b, din_p0_b, din_p1_b, dout_p0_b, dout_p1_b;
            din_hit_b = din_wr_en && ((din_wr_bk0 == b[3:0]) || (din_wr_dual && (din_wr_bk1 == b[3:0])));
            din_p0_b  = din_hit_b && !din_pool;
            din_p1_b  = din_hit_b &&  din_pool;
            dout_p0_b = dout_rd_en && (dout_rd_bank == b[3:0]) && !dout_pool;
            dout_p1_b = dout_rd_en && (dout_rd_bank == b[3:0]) &&  dout_pool;

            if ((c_wr_p0_en[b] && din_p0_b) || (c_wr_p1_en[b] && din_p1_b) ||
                (c_rd_p0_en[b] && dout_p0_b) || (c_rd_p1_en[b] && dout_p1_b)) begin
                uram_conflict_now = 1'b1;
            end

            p0_we[b] = 1'b0; p0_waddr[b] = 12'd0; p0_wdata[b] = 128'd0;
            p0_re[b] = 1'b0; p0_raddr[b] = 12'd0;
            p1_we[b] = 1'b0; p1_waddr[b] = 12'd0; p1_wdata[b] = 128'd0;
            p1_re[b] = 1'b0; p1_raddr[b] = 12'd0;

            if (c_rd_p0_en[b]) begin p0_re[b] = 1'b1; p0_raddr[b] = c_rd_p0_addr[b]; end
            if (c_rd_p1_en[b]) begin p1_re[b] = 1'b1; p1_raddr[b] = c_rd_p1_addr[b]; end

            if (c_wr_p0_en[b]) begin p0_we[b] = 1'b1; p0_waddr[b] = c_wr_p0_addr[b]; p0_wdata[b] = c_wr_p0_data[b]; end
            if (c_wr_p1_en[b]) begin p1_we[b] = 1'b1; p1_waddr[b] = c_wr_p1_addr[b]; p1_wdata[b] = c_wr_p1_data[b]; end

            if (din_p0_b)  begin p0_we[b] = 1'b1; p0_waddr[b] = din_wr_addr; p0_wdata[b] = din_wr_data; end
            if (din_p1_b)  begin p1_we[b] = 1'b1; p1_waddr[b] = din_wr_addr; p1_wdata[b] = din_wr_data; end
            if (dout_p0_b) begin p0_re[b] = 1'b1; p0_raddr[b] = dout_rd_addr; end
            if (dout_p1_b) begin p1_re[b] = 1'b1; p1_raddr[b] = dout_rd_addr; end
        end
    end

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            err_uram_conf <= 1'b0;
        end else if (reg_clr_err) begin
            err_uram_conf <= 1'b0;
        end else if (uram_conflict_now) begin
            err_uram_conf <= 1'b1;
        end
    end

    // 2-Stage Registered URAM -> PE & URAM -> VecPost Crossbar (Stage s4 bank mux -> Stage s5 unpack!)
    always_ff @(posedge aclk) begin
        for (int p = 0; p < PP_LOG; p++) begin
            uram_mux_s4[p] <= c_src_pool ? p1_rdata[rd_bank_map3[p]] : p0_rdata[rd_bank_map3[p]];
            for (int ch = 0; ch < 16; ch++) begin
                // PE activation unpack (supports c_dense_packed=1!)
                if (rd_pad_zero4[p]) begin
                    pe_act_in[p][ch] <= 8'sd0;
                end else if (pe_sparse_en) begin
                    pe_act_in[p][ch] <= $signed(uram_mux_s4[p][8*ch +: 8]);
                end else begin
                    int g_idx;
                    int s_idx;
                    logic [63:0] w64;
                    g_idx = ch >> 2;
                    s_idx = ch & 3;
                    w64   = (sc_dense_packed && rd_dhi4) ? uram_mux_s4[p][127:64] : uram_mux_s4[p][63:0];
                    if (s_idx < 2) pe_act_in[p][ch] <= $signed(w64[8*(g_idx*2 + s_idx) +: 8]);
                    else           pe_act_in[p][ch] <= 8'sd0;
                end

                // 8-px MaxPool3x3 input (OOB padded with -128!)
                vec_mp_in[p][ch] <= rd_pad_zero4[p] ? -8'sd128 : $signed(uram_mux_s4[p][8*ch +: 8]);
            end
        end

        // 4-px AvgPool2x2_i16 input (4 pixels x 8 signed INT16)
        for (int p = 0; p < 4; p++) begin
            for (int k = 0; k < 8; k++) begin
                vec_avg_in[p][k] <= rd_pad_zero4[p] ? 16'sd0 : $signed(uram_mux_s4[p][16*k +: 16]);
            end
        end

        // Dual-pool Vec inputs (A = src_pool, B = src_pool^1)
        vec_a_s4 <= c_src_pool ? p1_rdata[rd_bank_map3[0]] : p0_rdata[rd_bank_map3[0]];
        vec_b_s4 <= c_src_pool ? p0_rdata[rd_bank_map3[0]] : p1_rdata[rd_bank_map3[0]];

        for (int k = 0; k < 16; k++) begin
            vec_lut16_in_a[k] <= $signed(vec_a_s4[8*k +: 8]);
            vec_lut16_in_b[k] <= $signed(vec_b_s4[8*k +: 8]);
        end
        for (int k = 0; k < 8; k++) begin
            logic [63:0] a64, b64;
            a64 = rd_dhi4 ? vec_a_s4[127:64] : vec_a_s4[63:0];
            b64 = rd_dhi4 ? vec_b_s4[127:64] : vec_b_s4[63:0];
            vec_res_a_i8[k]  <= $signed(a64[8*k +: 8]);
            vec_res_b_i8[k]  <= $signed(b64[8*k +: 8]);
            vec_res_b_i16[k] <= $signed(vec_b_s4[16*k +: 16]);
        end

        vec_res_subop <= c_subop;
        vec_res_relu  <= sc_vec_relu;
        vec_res_ma    <= $signed(sc_pbase[25:10]);
        vec_res_mb    <= $signed(sc_vscale[15:0]);
        vec_res_sh    <= sc_vscale[20:16];

        vec_avg_relu  <= sc_vec_relu;
        vec_avg_mult  <= $signed(sc_pbase[25:10]);
        vec_avg_sh    <= sc_vscale[20:16];

        vec_lut16_relu <= sc_vec_relu;
    end

    // Main FSM-C Sequencer + Pipelined AGU + Pipelined Writeback + Cycle Counters
    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            c_state <= C_IDLE; c_done <= 1'b0;
            reg_cycle_cnt <= 32'd0; reg_total_cycles <= 32'd0;
            sc_mode <= 32'd0; sc_ohw <= 32'd0; sc_ihw <= 32'd0;
            sc_bases <= 32'd0; sc_pbase <= 32'd0; sc_vscale <= 32'd0; sc_dst_cfg <= 32'd0;
            sc_dense_packed <= 1'b0; sc_vec_relu <= 1'b0; sc_src_b_base <= 12'd0;
            sc_en_wr_i16 <= 1'b0; sc_en_wr_i8 <= 1'b1;
            param_re <= 1'b0; prm_rd_cnt <= 6'd0;
            prm_v1 <= 1'b0; prm_v2 <= 1'b0; prm_v3 <= 1'b0;
            wbuf_re[0] <= 1'b0; wbuf_re[1] <= 1'b0; ibuf_re[0] <= 1'b0; ibuf_re[1] <= 1'b0;
            oy_cnt <= 12'd0; ox_cnt <= 12'd0; kh_cnt <= 3'd0; kw_cnt <= 3'd0; k_max <= 3'd0;
            ic_cnt <= 8'd0; res_half_cnt <= 1'b0; w_row_cnt <= 9'd0;
            exp_out_beats <= 20'd0; got_out_beats <= 20'd0;
            exp_w_tiles <= 12'd0; exp_h_rows <= 12'd0; exp_c_mult <= 8'd1;
            exp_calc_d1 <= 1'b0; exp_calc_d2 <= 1'b0; exp_prod_d1 <= 20'd0;
            wb_x_cnt <= 12'd0; wb_y_cnt <= 12'd0; wb_row_off <= 12'd0; wb_i8_row_off <= 12'd0;
            wb_cb_cnt <= 8'd0; wb_half_cnt <= 1'b0;
            res_i8_lo64 <= 64'd0;
            for (int ap = 0; ap < 4; ap++) avg_i8_lo64[ap] <= 64'd0;
            src_row_m1 <= 12'd0; src_row_off <= 12'd0; src_row_p1 <= 12'd0; src_row_p2 <= 12'd0;
            src_b_row_off <= 12'd0;
            tile_cyc_cnt <= 4'd0; tile_wait_cnt <= 4'd0;
            agu_v0 <= 1'b0; agu_clr0 <= 1'b0; agu_cmt0 <= 1'b0; agu_dhi0 <= 1'b0; agu_op0 <= 3'd0;
            dual_v0 <= 1'b0; dual_half0 <= 1'b0; dual_op0 <= 3'd0; dual_bk0 <= 4'd0;
            dual_addr_a0 <= 12'd0; dual_addr_b0 <= 12'd0;
            wb_v0 <= 1'b0; wb_v1 <= 1'b0; wb_v2 <= 1'b0; wb_is_pair0 <= 1'b0;
            for (int lp = 0; lp < PP_PAIRS; lp++) wb_en0[lp] <= 1'b0;
            wb_sec_en0 <= 1'b0; wb_sec_bk0 <= 4'd0; wb_sec_addr0 <= 12'd0; wb_sec_data0 <= 128'd0;
            rd_v1 <= 1'b0; rd_v2 <= 1'b0; rd_v3 <= 1'b0; rd_v4 <= 1'b0;
            rd_clr1 <= 1'b0; rd_clr2 <= 1'b0; rd_clr3 <= 1'b0; rd_clr4 <= 1'b0;
            rd_cmt1 <= 1'b0; rd_cmt2 <= 1'b0; rd_cmt3 <= 1'b0; rd_cmt4 <= 1'b0;
            rd_dhi1 <= 1'b0; rd_dhi2 <= 1'b0; rd_dhi3 <= 1'b0; rd_dhi4 <= 1'b0;
            rd_op1 <= 3'd0; rd_op2 <= 3'd0; rd_op3 <= 3'd0; rd_op4 <= 3'd0;
            pe_valid_in <= 1'b0; pe_acc_clear <= 1'b0; pe_acc_commit <= 1'b0;
            vec_res_vld <= 1'b0; vec_avg_vld <= 1'b0; vec_avg_clr <= 1'b0; vec_avg_cmt <= 1'b0;
            vec_lut16_vld <= 1'b0; vec_mp_vld <= 1'b0; vec_mp_clr <= 1'b0; vec_mp_cmt <= 1'b0;
            for (int b = 0; b < 16; b++) begin
                c_rd_p0_en[b] <= 1'b0; c_rd_p1_en[b] <= 1'b0;
                c_wr_p0_en[b] <= 1'b0; c_wr_p1_en[b] <= 1'b0;
            end
        end else begin
            // Clear single-cycle strobes
            param_re     <= 1'b0;
            wbuf_re[0]   <= 1'b0; wbuf_re[1] <= 1'b0;
            ibuf_re[0]   <= 1'b0; ibuf_re[1] <= 1'b0;
            agu_v0       <= 1'b0;
            dual_v0      <= 1'b0;
            wb_v0        <= 1'b0;
            wb_sec_en0   <= 1'b0;
            wb_v1        <= wb_v0;
            wb_v2        <= wb_v1;
            exp_calc_d1  <= 1'b0;
            exp_calc_d2  <= exp_calc_d1;
            if (exp_calc_d1) exp_prod_d1 <= {8'd0, exp_w_tiles} * {8'd0, exp_h_rows};
            if (exp_calc_d2) begin
                if (c_op <= V3_COP_PE_DENSE)         exp_out_beats <= c_i16 ? (exp_prod_d1 << 4) : (exp_prod_d1 << 3);
                else if (c_op == V3_COP_VEC_LUT16)   exp_out_beats <= exp_prod_d2;
                else if (c_op == V3_COP_VEC_RES_DUAL)exp_out_beats <= exp_prod_d2 << 1; // 2 halves per ic_blk
                else if (c_op == V3_COP_VEC_AVG_I16) exp_out_beats <= exp_prod_d2 << 3; // 4 px * 2 halves per ic_blk
                else                                 exp_out_beats <= exp_prod_d2 << 2; // MaxPool: 4 beats/8-px tile
            end
            for (int b = 0; b < 16; b++) begin
                c_rd_p0_en[b] <= 1'b0; c_rd_p1_en[b] <= 1'b0;
                c_wr_p0_en[b] <= 1'b0; c_wr_p1_en[b] <= 1'b0;
            end

            // Stagger weight/index row addresses unconditionally by g=0..3
            w_raddr_d3 <= w_raddr_d2;
            w_raddr_d2 <= w_raddr_d1;
            w_raddr_d1 <= w_raddr_g0;

            // 4-cycle URAM read alignment pipeline
            rd_v4   <= rd_v3;   rd_v3   <= rd_v2;   rd_v2   <= rd_v1;   rd_v1   <= 1'b0;
            rd_clr4 <= rd_clr3; rd_clr3 <= rd_clr2; rd_clr2 <= rd_clr1; rd_clr1 <= 1'b0;
            rd_cmt4 <= rd_cmt3; rd_cmt3 <= rd_cmt2; rd_cmt2 <= rd_cmt1; rd_cmt1 <= 1'b0;
            rd_dhi4 <= rd_dhi3; rd_dhi3 <= rd_dhi2; rd_dhi2 <= rd_dhi1; rd_dhi1 <= 1'b0;
            rd_op4  <= rd_op3;  rd_op3  <= rd_op2;  rd_op2  <= rd_op1;  rd_op1  <= 3'd0;
            for (int p = 0; p < PP_LOG; p++) begin
                rd_bank_map3[p] <= rd_bank_map2[p]; rd_bank_map2[p] <= rd_bank_map1[p];
                rd_pad_zero4[p] <= rd_pad_zero3[p]; rd_pad_zero3[p] <= rd_pad_zero2[p]; rd_pad_zero2[p] <= rd_pad_zero1[p];
            end

            // Drive PE & VecPost valid/control strobes at Stage s5
            pe_valid_in   <= rd_v4 && (rd_op4 <= V3_COP_PE_DENSE);
            pe_acc_clear  <= rd_clr4;
            pe_acc_commit <= rd_cmt4;

            vec_lut16_vld <= rd_v4 && (rd_op4 == V3_COP_VEC_LUT16);
            vec_avg_vld   <= rd_v4 && (rd_op4 == V3_COP_VEC_AVG_I16);
            vec_avg_clr   <= rd_clr4;
            vec_avg_cmt   <= rd_cmt4;
            vec_res_vld   <= rd_v4 && (rd_op4 == V3_COP_VEC_RES_DUAL);
            vec_mp_vld    <= rd_v4 && (rd_op4 == V3_COP_VEC_MAXPOOL);
            vec_mp_clr    <= rd_clr4;
            vec_mp_cmt    <= rd_cmt4;

            // Stage-1 AGU Bank Scatter (PE / 8-px MaxPool / 4-px AvgPool OR Dual-Pool Vec)
            if (agu_v0) begin
                int n_px_act;
                n_px_act = (agu_op0 == V3_COP_VEC_AVG_I16) ? 4 : PP_LOG;
                for (int b = 0; b < 16; b++) begin
                    logic        hit;
                    logic [11:0] b_addr;
                    hit    = 1'b0;
                    b_addr = 12'd0;
                    for (int p = 0; p < PP_LOG; p++) begin
                        if ((p < n_px_act) && !agu_oob0[p] && (agu_bk0[p] == b[3:0])) begin
                            hit    = 1'b1;
                            b_addr = b_addr | agu_addr0[p];
                        end
                    end
                    if (hit) begin
                        if (!c_src_pool) begin c_rd_p0_en[b] <= 1'b1; c_rd_p0_addr[b] <= b_addr; end
                        else             begin c_rd_p1_en[b] <= 1'b1; c_rd_p1_addr[b] <= b_addr; end
                    end
                end
                if (agu_op0 <= V3_COP_PE_DENSE) begin
                    w_raddr_g0 <= agu_wrow0;
                    if (pe_sparse_en) begin
                        wbuf_re[c_w_bank] <= 1'b1;
                        ibuf_re[c_w_bank] <= 1'b1;
                    end else begin
                        wbuf_re[0] <= 1'b1;
                        wbuf_re[1] <= 1'b1;
                    end
                end
                rd_v1   <= 1'b1;
                rd_op1  <= agu_op0;
                rd_clr1 <= agu_clr0;
                rd_cmt1 <= agu_cmt0;
                rd_dhi1 <= agu_dhi0;
                for (int p = 0; p < PP_LOG; p++) begin
                    rd_bank_map1[p] <= agu_bk0[p];
                    rd_pad_zero1[p] <= agu_oob0[p];
                end
            end else if (dual_v0) begin
                // Independent Pool A (c_src_pool) and Pool B (~c_src_pool) simultaneous read!
                if (!c_src_pool) begin
                    c_rd_p0_en[dual_bk0]   <= 1'b1; c_rd_p0_addr[dual_bk0] <= dual_addr_a0;
                    c_rd_p1_en[dual_bk0]   <= 1'b1; c_rd_p1_addr[dual_bk0] <= dual_addr_b0;
                end else begin
                    c_rd_p1_en[dual_bk0]   <= 1'b1; c_rd_p1_addr[dual_bk0] <= dual_addr_a0;
                    c_rd_p0_en[dual_bk0]   <= 1'b1; c_rd_p0_addr[dual_bk0] <= dual_addr_b0;
                end
                rd_v1           <= 1'b1;
                rd_op1          <= dual_op0;
                rd_dhi1         <= dual_half0;
                rd_bank_map1[0] <= dual_bk0;
                rd_pad_zero1[0] <= 1'b0;
            end

            // Stage-1 Writeback Bank Scatter (supports 2-px primary pool + 1-px secondary pool!)
            if (wb_v0) begin
                for (int b = 0; b < 16; b++) begin
                    logic         w_hit;
                    logic [11:0]  w_a;
                    logic [127:0] w_d;
                    w_hit = 1'b0; w_a = 12'd0; w_d = 128'd0;
                    if (wb_is_pair0) begin
                        for (int lp = 0; lp < PP_PAIRS; lp++) begin
                            if (wb_en0[lp] && (wb_bk0[lp] == b[3:0])) begin
                                w_hit = 1'b1; w_a = wb_addr0[lp]; w_d = wb_data0[lp];
                            end
                        end
                    end else if (wb_en0[0] && (wb_bk0[0] == b[3:0])) begin
                        w_hit = 1'b1; w_a = wb_addr0[0]; w_d = wb_data0[0];
                    end

                    if (w_hit) begin
                        if (!c_dst_pool) begin c_wr_p0_en[b] <= 1'b1; c_wr_p0_addr[b] <= w_a; c_wr_p0_data[b] <= w_d; end
                        else             begin c_wr_p1_en[b] <= 1'b1; c_wr_p1_addr[b] <= w_a; c_wr_p1_data[b] <= w_d; end
                    end

                    // Simultaneous secondary pool write (RES_DUAL out_i8 -> ~c_dst_pool!)
                    if (wb_sec_en0 && (wb_sec_bk0 == b[3:0])) begin
                        if (!c_dst_pool) begin c_wr_p1_en[b] <= 1'b1; c_wr_p1_addr[b] <= wb_sec_addr0; c_wr_p1_data[b] <= wb_sec_data0; end
                        else             begin c_wr_p0_en[b] <= 1'b1; c_wr_p0_addr[b] <= wb_sec_addr0; c_wr_p0_data[b] <= wb_sec_data0; end
                    end
                end
            end

            // Param BRAM 3-cycle read alignment
            prm_v3   <= prm_v2;   prm_v2   <= prm_v1;   prm_v1   <= 1'b0;
            prm_idx3 <= prm_idx2; prm_idx2 <= prm_idx1;
            if (prm_v3) begin
                active_c48[prm_idx3]  <= $signed(param_rdata[47:0]);
                active_mult[prm_idx3] <= $signed(param_rdata[79:64]);
                active_sh[prm_idx3]   <= param_rdata[84:80];
            end

            // Hardware Cycle Counters
            if (reg_clr_tot_cyc) reg_total_cycles <= 32'd0;
            if (c_busy) begin
                reg_cycle_cnt    <= reg_cycle_cnt + 32'd1;
                reg_total_cycles <= reg_total_cycles + 32'd1;
            end

            // Stage-0 Writeback Capture (all 6 Compute Ops!)
            if (pe_out_valid) begin
                logic [7:0] wy_ring;
                wy_ring = wb_y_cnt[7:0] & c_ymask;
                got_out_beats <= got_out_beats + 20'd1;
                wb_v0         <= 1'b1;
                wb_is_pair0   <= 1'b1;
                for (int lp = 0; lp < PP_PAIRS; lp++) begin
                    logic [11:0] wx;
                    wx = wb_x_cnt + lp[11:0];
                    wb_en0[lp]   <= c_i16 ? 1'b1 : (wx < c_ow);
                    wb_bk0[lp]   <= wx[3:0] ^ {3'b000, wy_ring[1]};
                    wb_addr0[lp] <= wb_row_off + (calc_x_off(wx[10:0], c_dst_ch_blks) | {11'd0, pe_out_beat_idx[0]});
                    wb_data0[lp] <= pe_out_word[lp];
                end
                if (pe_out_beat_idx[0] == 1'b1) begin
                    if (c_i16 ? (wb_x_cnt + PP_PAIRS[11:0] >= c_ow)
                              : ((pe_out_beat_idx[2:0] == 3'd7) && (wb_x_cnt + PP_PAIRS[11:0] >= c_ow))) begin
                        wb_x_cnt   <= 12'd0;
                        wb_y_cnt   <= wb_y_cnt + 12'd1;
                        wb_row_off <= wb_row_off + {1'b0, c_dst_rstride};
                    end else begin
                        wb_x_cnt <= wb_x_cnt + PP_PAIRS[11:0];
                    end
                end
            end else if (vec_mp_out_vld) begin
                // 8-px MaxPool3x3_s2: 2 px/cyc x 4 beats drain!
                logic [7:0] wy_ring;
                wy_ring = wb_y_cnt[7:0] & c_ymask;
                got_out_beats <= got_out_beats + 20'd1;
                wb_v0         <= 1'b1;
                wb_is_pair0   <= 1'b1;
                for (int lp = 0; lp < 2; lp++) begin
                    logic [11:0] wx;
                    wx = wb_x_cnt + {9'd0, vec_mp_out_pair, lp[0]};
                    wb_en0[lp]   <= (wx < c_ow);
                    wb_bk0[lp]   <= wx[3:0] ^ {3'b000, wy_ring[1]};
                    wb_addr0[lp] <= wb_row_off + calc_x_off(wx[10:0], c_dst_ch_blks) + {4'd0, wb_cb_cnt};
                    wb_data0[lp] <= vec_mp_out_word[lp];
                end
                if (vec_mp_out_pair == 2'd3) begin
                    if (wb_cb_cnt + 8'd1 >= c_ic_blks) begin
                        wb_cb_cnt <= 8'd0;
                        if (wb_x_cnt + 12'd8 >= c_ow) begin
                            wb_x_cnt   <= 12'd0;
                            wb_y_cnt   <= wb_y_cnt + 12'd1;
                            wb_row_off <= wb_row_off + {1'b0, c_dst_rstride};
                        end else begin
                            wb_x_cnt <= wb_x_cnt + 12'd8;
                        end
                    end else begin
                        wb_cb_cnt <= wb_cb_cnt + 8'd1;
                    end
                end
            end else if (vec_lut16_out_vld) begin
                // u_vec_lut16: 16 ch/cyc -> 128b write to c_dst_pool
                logic [7:0] wy_ring;
                wy_ring = wb_y_cnt[7:0] & c_ymask;
                got_out_beats <= got_out_beats + 20'd1;
                wb_v0         <= 1'b1;
                wb_is_pair0   <= 1'b0;
                wb_en0[0]     <= 1'b1;
                wb_bk0[0]     <= wb_x_cnt[3:0] ^ {3'b000, wy_ring[1]};
                wb_addr0[0]   <= wb_row_off + calc_x_off(wb_x_cnt[10:0], c_dst_ch_blks) + {4'd0, wb_cb_cnt};
                wb_data0[0]   <= vec_lut16_out_word;
                if (wb_cb_cnt + 8'd1 >= c_ic_blks) begin
                    wb_cb_cnt <= 8'd0;
                    if (wb_x_cnt + 12'd1 >= c_ow) begin
                        wb_x_cnt   <= 12'd0;
                        wb_y_cnt   <= wb_y_cnt + 12'd1;
                        wb_row_off <= wb_row_off + {1'b0, c_dst_rstride};
                    end else begin
                        wb_x_cnt <= wb_x_cnt + 12'd1;
                    end
                end else begin
                    wb_cb_cnt <= wb_cb_cnt + 8'd1;
                end
            end else if (vec_dsp_out_vld) begin
                logic [7:0] wy_ring;
                wy_ring = wb_y_cnt[7:0] & c_ymask;
                got_out_beats <= got_out_beats + 20'd1;
                if (vec_dsp_out_is_avg) begin
                    // 4-px AvgPool2x2_i16: 64b->128b odd/even pack per pixel (avg_i8_lo64[0..3])!
                    logic [11:0] wx;
                    wx = wb_x_cnt + {10'd0, vec_dsp_out_avg_px};
                    if (!wb_half_cnt) begin
                        avg_i8_lo64[vec_dsp_out_avg_px] <= vec_dsp_i8_word64;
                    end else begin
                        wb_v0       <= 1'b1;
                        wb_is_pair0 <= 1'b0;
                        wb_en0[0]   <= (wx < c_ow);
                        wb_bk0[0]   <= wx[3:0] ^ {3'b000, wy_ring[1]};
                        wb_addr0[0] <= wb_row_off + calc_x_off(wx[10:0], c_dst_ch_blks) + {4'd0, wb_cb_cnt};
                        wb_data0[0] <= {vec_dsp_i8_word64, avg_i8_lo64[vec_dsp_out_avg_px]};
                    end
                    if (vec_dsp_out_avg_px == 2'd3) begin
                        if (!wb_half_cnt) begin
                            wb_half_cnt <= 1'b1;
                        end else begin
                            wb_half_cnt <= 1'b0;
                            if (wb_cb_cnt + 8'd1 >= c_ic_blks) begin
                                wb_cb_cnt <= 8'd0;
                                if (wb_x_cnt + 12'd4 >= c_ow) begin
                                    wb_x_cnt   <= 12'd0;
                                    wb_y_cnt   <= wb_y_cnt + 12'd1;
                                    wb_row_off <= wb_row_off + {1'b0, c_dst_rstride};
                                end else begin
                                    wb_x_cnt <= wb_x_cnt + 12'd4;
                                end
                            end else begin
                                wb_cb_cnt <= wb_cb_cnt + 8'd1;
                            end
                        end
                    end
                end else begin
                    // COP_VEC_RES_DUAL: simultaneous c_dst_pool (128b i16 every beat) + ~c_dst_pool (64b->128b i8 every 2 beats)!
                    logic [3:0] wbk;
                    wbk = wb_x_cnt[3:0] ^ {3'b000, wy_ring[1]};
                    wb_v0       <= sc_en_wr_i16 || (sc_en_wr_i8 && wb_half_cnt);
                    wb_is_pair0 <= 1'b0;
                    wb_en0[0]   <= sc_en_wr_i16;
                    wb_bk0[0]   <= wbk;
                    wb_addr0[0] <= wb_row_off + calc_x_off(wb_x_cnt[10:0], {c_ic_blks[6:0], 1'b0})
                                   + {3'd0, wb_cb_cnt, wb_half_cnt};
                    wb_data0[0] <= vec_dsp_i16_word;

                    if (!wb_half_cnt) begin
                        res_i8_lo64 <= vec_dsp_i8_word64;
                        wb_sec_en0  <= 1'b0;
                        wb_half_cnt <= 1'b1;
                    end else begin
                        wb_sec_en0   <= sc_en_wr_i8;
                        wb_sec_bk0   <= wbk;
                        wb_sec_addr0 <= wb_i8_row_off + calc_x_off(wb_x_cnt[10:0], c_ic_blks) + {4'd0, wb_cb_cnt};
                        wb_sec_data0 <= {vec_dsp_i8_word64, res_i8_lo64};
                        wb_half_cnt  <= 1'b0;
                        if (wb_cb_cnt + 8'd1 >= c_ic_blks) begin
                            wb_cb_cnt <= 8'd0;
                            if (wb_x_cnt + 12'd1 >= c_ow) begin
                                wb_x_cnt      <= 12'd0;
                                wb_y_cnt      <= wb_y_cnt + 12'd1;
                                wb_row_off    <= wb_row_off    + {1'b0, c_dst_rstride};
                                wb_i8_row_off <= wb_i8_row_off + {1'b0, c_src_rstride};
                            end else begin
                                wb_x_cnt <= wb_x_cnt + 12'd1;
                            end
                        end else begin
                            wb_cb_cnt <= wb_cb_cnt + 8'd1;
                        end
                    end
                end
            end

            // Main FSM-C State Transitions
            case (c_state)
                C_IDLE: begin
                    if (cmd_fire_c || (pulse_start_c && !quiesce_req)) begin
                        logic [31:0] m_w, ohw_w, ihw_w, bas_w, pb_w, vs_w, dc_w;
                        logic [2:0]  op_s;
                        logic [11:0] rs, ow_s, oh_s, sb_s, db_s, sbb_s, dbi8_s;
                        logic [7:0]  ic_s, dcb_s;

                        if (cmd_fire_c) begin
                            m_w = cw1; ohw_w = cw2; ihw_w = cw3; bas_w = cw4; pb_w = cw5; vs_w = cw6; dc_w = cw7;
                            sc_dense_packed <= cw0[11];
                            sc_vec_relu     <= cw0[12];
                            sc_src_b_base   <= cw0[24:13];
                            sc_en_wr_i16    <= cw0[25];
                            sc_en_wr_i8     <= cw0[26];
                            sbb_s           = cw0[24:13];
                        end else begin
                            m_w = reg_c_mode; ohw_w = reg_c_ohw; ihw_w = reg_c_ihw;
                            bas_w = reg_c_bases; pb_w = reg_c_pbase; vs_w = reg_c_vscale; dc_w = reg_c_dst_cfg;
                            sc_dense_packed <= 1'b0;
                            sc_vec_relu     <= reg_c_mode[9];
                            sc_src_b_base   <= reg_c_bases[11:0];
                            sc_en_wr_i16    <= 1'b0;
                            sc_en_wr_i8     <= 1'b1;
                            sbb_s           = reg_c_bases[11:0];
                        end

                        sc_mode <= m_w; sc_ohw <= ohw_w; sc_ihw <= ihw_w;
                        sc_bases <= bas_w; sc_pbase <= pb_w; sc_vscale <= vs_w; sc_dst_cfg <= dc_w;

                        op_s   = m_w[2:0];
                        oh_s   = ohw_w[11:0];
                        ow_s   = ohw_w[23:12];
                        ic_s   = (ihw_w[31:24] == 8'd0) ? 8'd1 : ihw_w[31:24];
                        rs     = {1'b0, vs_w[31:21]};
                        sb_s   = bas_w[11:0];
                        db_s   = bas_w[23:12];
                        dcb_s  = (op_s == V3_COP_VEC_RES_DUAL) ? 8'd0 : dc_w[26:19];
                        dbi8_s = dc_w[23:12];

                        c_done        <= 1'b0;
                        reg_cycle_cnt <= 32'd0;
                        prm_rd_cnt    <= 6'd0;
                        oy_cnt <= 12'd0; ox_cnt <= 12'd0;
                        kh_cnt <= 3'd0;  kw_cnt <= 3'd0; ic_cnt <= 8'd0; res_half_cnt <= 1'b0;
                        w_row_cnt     <= {1'b0, bas_w[31:24]};
                        wb_x_cnt <= 12'd0; wb_y_cnt <= 12'd0; wb_cb_cnt <= 8'd0; wb_half_cnt <= 1'b0;
                        wb_row_off    <= db_s + {4'd0, dcb_s};
                        wb_i8_row_off <= dbi8_s;
                        src_row_m1    <= sb_s - rs;
                        src_row_off   <= sb_s;
                        src_row_p1    <= sb_s + rs;
                        src_row_p2    <= sb_s + (rs << 1);
                        src_b_row_off <= sbb_s;
                        got_out_beats <= 20'd0;
                        tile_cyc_cnt  <= 4'd0; tile_wait_cnt <= 4'd0;

                        k_max <= (op_s == V3_COP_VEC_AVG_I16) ? 3'd1
                               : (op_s == V3_COP_VEC_MAXPOOL) ? 3'd2
                               : ((m_w[13:12] == 2'd0) ? 3'd0 : 3'd2);

                        exp_h_rows  <= oh_s;
                        exp_c_mult  <= ic_s;
                        exp_calc_d1 <= 1'b1;

                        if (op_s <= V3_COP_PE_DENSE) begin
                            exp_w_tiles <= (ow_s + PP_LOG[11:0] - 12'd1) >> $clog2(PP_LOG);
                            c_state     <= C_LOAD_PRM;
                        end else if (op_s == V3_COP_VEC_MAXPOOL) begin
                            exp_w_tiles <= (ow_s + 12'd7) >> 3;
                            c_state     <= C_RUN_VEC;
                        end else if (op_s == V3_COP_VEC_AVG_I16) begin
                            exp_w_tiles <= (ow_s + 12'd3) >> 2;
                            c_state     <= C_RUN_VEC;
                        end else begin
                            exp_w_tiles <= ow_s;
                            c_state     <= C_RUN_VEC;
                        end
                    end
                end

                C_LOAD_PRM: begin
                    if (prm_rd_cnt < 6'd32) begin
                        param_re    <= 1'b1;
                        param_raddr <= sc_pbase[9:0] + {4'd0, prm_rd_cnt};
                        prm_v1      <= 1'b1;
                        prm_idx1    <= prm_rd_cnt[4:0];
                        prm_rd_cnt  <= prm_rd_cnt + 6'd1;
                    end else if (!prm_v1 && !prm_v2 && !prm_v3) begin
                        c_state <= C_RUN_PE;
                    end
                end

                C_RUN_PE: begin
                    if (tile_wait_cnt != 4'd0) begin
                        tile_wait_cnt <= tile_wait_cnt - 4'd1;
                    end else begin
                        logic        is_first_k, is_last_k;
                        logic [11:0] iy_row_off, base_src_ic;
                        logic [7:0]  ic_xoff_blks;
                        logic [3:0]  min_cyc;
                        logic signed [12:0] iy_s;
                        logic [11:0] iy_u;
                        logic [7:0]  y_ring;
                        logic        y_oob;

                        is_first_k = (kh_cnt == 3'd0) && (kw_cnt == 3'd0) && (ic_cnt == 8'd0);
                        is_last_k  = (kh_cnt == k_max) && (kw_cnt == k_max) && (ic_cnt + 8'd1 >= c_ic_blks);
                        min_cyc    = c_i16 ? 4'd15 : 4'd7;

                        if (c_pad_y) begin
                            case (kh_cnt[1:0])
                                2'd0:    iy_row_off = src_row_m1;
                                2'd1:    iy_row_off = src_row_off;
                                default: iy_row_off = src_row_p1;
                            endcase
                        end else begin
                            case (kh_cnt[1:0])
                                2'd0:    iy_row_off = src_row_off;
                                2'd1:    iy_row_off = src_row_p1;
                                default: iy_row_off = src_row_p2;
                            endcase
                        end

                        iy_s   = (c_stride2 ? $signed({1'b0, oy_cnt << 1}) : $signed({1'b0, oy_cnt}))
                                 + $signed({10'd0, kh_cnt}) - (c_pad_y ? 13'sd1 : 13'sd0);
                        y_oob  = (iy_s < 13'sd0) || (iy_s >= $signed({1'b0, c_ih}));
                        iy_u   = y_oob ? 12'd0 : iy_s[11:0];
                        y_ring = iy_u[7:0] & c_ymask;

                        // Exact c_dense_packed=1 word addressing (#39 Intercept #3!)
                        ic_xoff_blks = sc_dense_packed ? ((c_ic_blks + 8'd1) >> 1) : c_ic_blks;
                        base_src_ic  = iy_row_off + (sc_dense_packed ? {5'd0, ic_cnt[7:1]} : {4'd0, ic_cnt});

                        agu_v0    <= 1'b1;
                        agu_op0   <= c_op;
                        agu_clr0  <= is_first_k;
                        agu_cmt0  <= is_last_k;
                        agu_dhi0  <= ic_cnt[0];
                        agu_wrow0 <= w_row_cnt;
                        for (int p = 0; p < PP_LOG; p++) begin
                            logic signed [12:0] ix_s;
                            logic [11:0] ix_u, px_x;
                            logic        oob;
                            px_x = ox_cnt + p[11:0];
                            ix_s = (c_stride2 ? $signed({1'b0, px_x << 1}) : $signed({1'b0, px_x}))
                                   + $signed({10'd0, kw_cnt}) - (c_pad_en ? 13'sd1 : 13'sd0);
                            oob  = y_oob || (ix_s < 13'sd0) || (ix_s >= $signed({1'b0, c_iw}));
                            ix_u = oob ? 12'd0 : ix_s[11:0];
                            agu_bk0[p]   <= ix_u[3:0] ^ {3'b000, y_ring[1]};
                            agu_oob0[p]  <= oob;
                            agu_addr0[p] <= base_src_ic + calc_x_off(ix_u[10:0], ic_xoff_blks);
                        end

                        if (!is_last_k) begin
                            if (tile_cyc_cnt != 4'd15) tile_cyc_cnt <= tile_cyc_cnt + 4'd1;
                            w_row_cnt <= w_row_cnt + 9'd1;
                            if (ic_cnt + 8'd1 >= c_ic_blks) begin
                                ic_cnt <= 8'd0;
                                if (kw_cnt >= k_max) begin
                                    kw_cnt <= 3'd0; kh_cnt <= kh_cnt + 3'd1;
                                end else begin
                                    kw_cnt <= kw_cnt + 3'd1;
                                end
                            end else begin
                                ic_cnt <= ic_cnt + 8'd1;
                            end
                        end else begin
                            tile_cyc_cnt  <= 4'd0;
                            tile_wait_cnt <= (tile_cyc_cnt < min_cyc) ? (min_cyc - tile_cyc_cnt) : 4'd0;
                            w_row_cnt <= {1'b0, sc_bases[31:24]};
                            ic_cnt <= 8'd0; kw_cnt <= 3'd0; kh_cnt <= 3'd0;
                            if (ox_cnt + PP_LOG[11:0] >= c_ow) begin
                                ox_cnt <= 12'd0;
                                if (oy_cnt + 12'd1 >= c_oh) begin
                                    c_state <= C_DRAIN_PE;
                                end else begin
                                    logic [11:0] y_step;
                                    y_step = c_stride2 ? {c_src_rstride, 1'b0} : {1'b0, c_src_rstride};
                                    oy_cnt      <= oy_cnt + 12'd1;
                                    src_row_m1  <= src_row_m1  + y_step;
                                    src_row_off <= src_row_off + y_step;
                                    src_row_p1  <= src_row_p1  + y_step;
                                    src_row_p2  <= src_row_p2  + y_step;
                                end
                            end else begin
                                ox_cnt <= ox_cnt + PP_LOG[11:0];
                            end
                        end
                    end
                end

                C_DRAIN_PE: begin
                    if (!exp_calc_d1 && !exp_calc_d2 && got_out_beats >= exp_out_beats && !wb_v0 && !wb_v1 && !wb_v2) begin
                        c_done  <= 1'b1;
                        c_state <= C_IDLE;
                    end
                end

                C_RUN_VEC: begin
                    if (c_op == V3_COP_VEC_LUT16) begin
                        // 16 ch/cyc Q8.7 dual-table LUT16 ResAdd (+ReLU)
                        logic [7:0] y_ring;
                        logic [11:0] x_off;
                        y_ring = oy_cnt[7:0] & c_ymask;
                        x_off  = calc_x_off(ox_cnt[10:0], c_ic_blks) + {4'd0, ic_cnt};

                        dual_v0      <= 1'b1;
                        dual_op0     <= V3_COP_VEC_LUT16;
                        dual_half0   <= 1'b0;
                        dual_bk0     <= ox_cnt[3:0] ^ {3'b000, y_ring[1]};
                        dual_addr_a0 <= src_row_off   + x_off;
                        dual_addr_b0 <= src_b_row_off + x_off;

                        if (ic_cnt + 8'd1 >= c_ic_blks) begin
                            ic_cnt <= 8'd0;
                            if (ox_cnt + 12'd1 >= c_ow) begin
                                ox_cnt <= 12'd0;
                                if (oy_cnt + 12'd1 >= c_oh) begin
                                    c_state <= C_DRAIN_VEC;
                                end else begin
                                    oy_cnt        <= oy_cnt + 12'd1;
                                    src_row_off   <= src_row_off   + {1'b0, c_src_rstride};
                                    src_b_row_off <= src_b_row_off + {1'b0, c_src_rstride};
                                end
                            end else begin
                                ox_cnt <= ox_cnt + 12'd1;
                            end
                        end else begin
                            ic_cnt <= ic_cnt + 8'd1;
                        end

                    end else if (c_op == V3_COP_VEC_RES_DUAL) begin
                        // 8 ch/cyc Q8.7 Dual-Tap ResAdd (sub_op=0: i8+i8, sub_op=1: i8+i16)
                        logic [7:0]  y_ring;
                        logic [11:0] x_off_i8, x_off_i16;
                        y_ring    = oy_cnt[7:0] & c_ymask;
                        x_off_i8  = calc_x_off(ox_cnt[10:0], c_ic_blks) + {4'd0, ic_cnt};
                        x_off_i16 = calc_x_off(ox_cnt[10:0], {c_ic_blks[6:0], 1'b0}) + {3'd0, ic_cnt, res_half_cnt};

                        dual_v0      <= 1'b1;
                        dual_op0     <= V3_COP_VEC_RES_DUAL;
                        dual_half0   <= res_half_cnt;
                        dual_bk0     <= ox_cnt[3:0] ^ {3'b000, y_ring[1]};
                        dual_addr_a0 <= src_row_off + x_off_i8;
                        dual_addr_b0 <= src_b_row_off + (c_subop ? x_off_i16 : x_off_i8);

                        if (!res_half_cnt) begin
                            res_half_cnt <= 1'b1;
                        end else begin
                            res_half_cnt <= 1'b0;
                            if (ic_cnt + 8'd1 >= c_ic_blks) begin
                                ic_cnt <= 8'd0;
                                if (ox_cnt + 12'd1 >= c_ow) begin
                                    ox_cnt <= 12'd0;
                                    if (oy_cnt + 12'd1 >= c_oh) begin
                                        c_state <= C_DRAIN_VEC;
                                    end else begin
                                        oy_cnt        <= oy_cnt + 12'd1;
                                        src_row_off   <= src_row_off   + {1'b0, c_src_rstride};
                                        src_b_row_off <= src_b_row_off + {1'b0, (c_subop ? c_dst_rstride : c_src_rstride)};
                                    end
                                end else begin
                                    ox_cnt <= ox_cnt + 12'd1;
                                end
                            end else begin
                                ic_cnt <= ic_cnt + 8'd1;
                            end
                        end

                    end else if (c_op == V3_COP_VEC_AVG_I16) begin
                        // 4-px Parallel Q8.7 INT16 AvgPool2x2_s2 (0 bank conflicts, 100% DSP utilization!)
                        logic        is_f, is_l, y_oob;
                        logic [11:0] iy_u, iy_row_off, base_src_ic16;
                        logic [7:0]  y_ring, ic16_blks;
                        is_f          = (kh_cnt == 3'd0) && (kw_cnt == 3'd0);
                        is_l          = (kh_cnt == 3'd1) && (kw_cnt == 3'd1);
                        iy_u          = (oy_cnt << 1) + {9'd0, kh_cnt};
                        y_oob         = (iy_u >= c_ih);
                        y_ring        = iy_u[7:0] & c_ymask;
                        iy_row_off    = (kh_cnt == 3'd0) ? src_row_off : src_row_p1;
                        ic16_blks     = {c_ic_blks[6:0], 1'b0};
                        base_src_ic16 = iy_row_off + {3'd0, ic_cnt, res_half_cnt};

                        agu_v0   <= 1'b1;
                        agu_op0  <= V3_COP_VEC_AVG_I16;
                        agu_clr0 <= is_f;
                        agu_cmt0 <= is_l;
                        agu_dhi0 <= res_half_cnt;
                        for (int p = 0; p < 4; p++) begin
                            logic [11:0] ix_u;
                            logic        oob;
                            ix_u = ((ox_cnt + p[11:0]) << 1) + {9'd0, kw_cnt};
                            oob  = y_oob || (ix_u >= c_iw);
                            agu_bk0[p]   <= ix_u[3:0] ^ {3'b000, y_ring[1]};
                            agu_oob0[p]  <= oob;
                            agu_addr0[p] <= base_src_ic16 + calc_x_off(ix_u[10:0], ic16_blks);
                        end
                        for (int p = 4; p < PP_LOG; p++) begin
                            agu_oob0[p] <= 1'b1;
                        end

                        if (!is_l) begin
                            if (kw_cnt >= 3'd1) begin kw_cnt <= 3'd0; kh_cnt <= kh_cnt + 3'd1; end
                            else                kw_cnt <= kw_cnt + 3'd1;
                        end else begin
                            kw_cnt <= 3'd0; kh_cnt <= 3'd0;
                            if (!res_half_cnt) begin
                                res_half_cnt <= 1'b1;
                            end else begin
                                res_half_cnt <= 1'b0;
                                if (ic_cnt + 8'd1 >= c_ic_blks) begin
                                    ic_cnt <= 8'd0;
                                    if (ox_cnt + 12'd4 >= c_ow) begin
                                        ox_cnt <= 12'd0;
                                        if (oy_cnt + 12'd1 >= c_oh) begin
                                            c_state <= C_DRAIN_VEC;
                                        end else begin
                                            logic [11:0] vy_step;
                                            vy_step = {c_src_rstride, 1'b0};
                                            oy_cnt      <= oy_cnt + 12'd1;
                                            src_row_off <= src_row_off + vy_step;
                                            src_row_p1  <= src_row_p1  + vy_step;
                                        end
                                    end else begin
                                        ox_cnt <= ox_cnt + 12'd4;
                                    end
                                end else begin
                                    ic_cnt <= ic_cnt + 8'd1;
                                end
                            end
                        end

                    end else begin
                        // V3_COP_VEC_MAXPOOL (8-px Parallel MaxPool3x3_s2, reuses PE 8-px crossbar!)
                        logic        is_f, is_l, y_oob;
                        logic [11:0] iy_row_off, iy_u, base_src_ic;
                        logic signed [12:0] iy_s;
                        logic [7:0]  y_ring;
                        is_f = (kh_cnt == 3'd0) && (kw_cnt == 3'd0);
                        is_l = (kh_cnt == k_max) && (kw_cnt == k_max);

                        if (c_pad_y) begin
                            case (kh_cnt[1:0])
                                2'd0:    iy_row_off = src_row_m1;
                                2'd1:    iy_row_off = src_row_off;
                                default: iy_row_off = src_row_p1;
                            endcase
                        end else begin
                            case (kh_cnt[1:0])
                                2'd0:    iy_row_off = src_row_off;
                                2'd1:    iy_row_off = src_row_p1;
                                default: iy_row_off = src_row_p2;
                            endcase
                        end

                        iy_s        = (c_stride2 ? $signed({1'b0, oy_cnt << 1}) : $signed({1'b0, oy_cnt}))
                                      + $signed({10'd0, kh_cnt}) - (c_pad_y ? 13'sd1 : 13'sd0);
                        y_oob       = (iy_s < 13'sd0) || (iy_s >= $signed({1'b0, c_ih}));
                        iy_u        = y_oob ? 12'd0 : iy_s[11:0];
                        y_ring      = iy_u[7:0] & c_ymask;
                        base_src_ic = iy_row_off + {4'd0, ic_cnt};

                        agu_v0   <= 1'b1;
                        agu_op0  <= V3_COP_VEC_MAXPOOL;
                        agu_clr0 <= is_f;
                        agu_cmt0 <= is_l;
                        agu_dhi0 <= 1'b0;
                        for (int p = 0; p < PP_LOG; p++) begin
                            logic signed [12:0] ix_s;
                            logic [11:0] ix_u, px_x;
                            logic        oob;
                            px_x = ox_cnt + p[11:0];
                            ix_s = (c_stride2 ? $signed({1'b0, px_x << 1}) : $signed({1'b0, px_x}))
                                   + $signed({10'd0, kw_cnt}) - (c_pad_en ? 13'sd1 : 13'sd0);
                            oob  = y_oob || (ix_s < 13'sd0) || (ix_s >= $signed({1'b0, c_iw}));
                            ix_u = oob ? 12'd0 : ix_s[11:0];
                            agu_bk0[p]   <= ix_u[3:0] ^ {3'b000, y_ring[1]};
                            agu_oob0[p]  <= oob;
                            agu_addr0[p] <= base_src_ic + calc_x_off(ix_u[10:0], c_ic_blks);
                        end

                        if (!is_l) begin
                            if (kw_cnt >= k_max) begin kw_cnt <= 3'd0; kh_cnt <= kh_cnt + 3'd1; end
                            else                 kw_cnt <= kw_cnt + 3'd1;
                        end else begin
                            kw_cnt <= 3'd0; kh_cnt <= 3'd0;
                            if (ic_cnt + 8'd1 >= c_ic_blks) begin
                                ic_cnt <= 8'd0;
                                if (ox_cnt + PP_LOG[11:0] >= c_ow) begin
                                    ox_cnt <= 12'd0;
                                    if (oy_cnt + 12'd1 >= c_oh) begin
                                        c_state <= C_DRAIN_VEC;
                                    end else begin
                                        logic [11:0] vy_step;
                                        vy_step = c_stride2 ? {c_src_rstride, 1'b0} : {1'b0, c_src_rstride};
                                        oy_cnt      <= oy_cnt + 12'd1;
                                        src_row_m1  <= src_row_m1  + vy_step;
                                        src_row_off <= src_row_off + vy_step;
                                        src_row_p1  <= src_row_p1  + vy_step;
                                        src_row_p2  <= src_row_p2  + vy_step;
                                    end
                                end else begin
                                    ox_cnt <= ox_cnt + PP_LOG[11:0];
                                end
                            end else begin
                                ic_cnt <= ic_cnt + 8'd1;
                            end
                        end
                    end
                end

                C_DRAIN_VEC: begin
                    if (!exp_calc_d1 && !exp_calc_d2 && got_out_beats >= exp_out_beats && !agu_v0 && !dual_v0 && !wb_v0 && !wb_v1 && !wb_v2) begin
                        c_done  <= 1'b1;
                        c_state <= C_IDLE;
                    end
                end

                default: c_state <= C_IDLE;
            endcase
        end
    end

endmodule
