// =============================================================================
// rtdetr_v3_axi_master.sv
// V3.0 ("RTD6") Lean Native 128-bit AXI4 Read & Write Masters for XCZU15EG HP0/1/2
//
// Features (100% clk_1x 250 MHz, 0 DSP, 0 URAM, 0 BRAM):
//   - Full 2-entry registered AXI4 Skid Buffers on AR/R/AW/W boundaries
//   - Exact 40-bit physical addressing (DDR_LOW + DDR_HIGH 0x8_0000_0000)
//   - Hardware 4KB boundary auto-splitter + MAX_BURST=64 (AxLEN <= 63)
//   - Strict 16B aligned INCR bursts (AxSIZE=3'b100, AxID=1'b0, AxCACHE=4'b0011)
//   - 2D row-strided transfers + optional vertical up2x (each source row read 2x)
//   - Exact fifo_lvl + committed_w_beats AW gating (zero W bubbles, zero deadlock)
//   - Exact BVALID&&BREADY completion barrier (busy stays 1 until b_inflight==0)
//   - Deadlock-proof Quiesce-Drain FSM on soft reset / Watchdog timeout:
//       * Reset ONLY by hard aresetn (never drops ARVALID/AWVALID/WVALID!)
//       * Pads all in-flight AW bursts with WSTRB=16'h0000 to WLAST=1
//       * Drains all outstanding R and B responses before asserting quiesced=1
// =============================================================================
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// 1. Registered 2-Entry AXI Valid/Ready Skid Buffer (Zero Combinational Path!)
// -----------------------------------------------------------------------------
module rtdetr_v3_skid_buf #(
    parameter int WIDTH = 128
) (
    input  logic             clk,
    input  logic             rst_n,

    input  logic [WIDTH-1:0] s_data,
    input  logic             s_valid,
    output logic             s_ready,

    output logic [WIDTH-1:0] m_data,
    output logic             m_valid,
    input  logic             m_ready,

    output logic             empty
);
    logic [WIDTH-1:0] main_data, skid_data;
    logic             main_valid, skid_valid;

    assign m_data  = main_data;
    assign m_valid = main_valid;
    assign s_ready = !skid_valid;
    assign empty   = !main_valid && !skid_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            main_valid <= 1'b0;
            skid_valid <= 1'b0;
            main_data  <= '0;
            skid_data  <= '0;
        end else begin
            if (main_valid && m_ready) begin
                if (skid_valid) begin
                    main_data  <= skid_data;
                    main_valid <= 1'b1;
                    skid_valid <= 1'b0;
                end else if (s_valid && s_ready) begin
                    main_data  <= s_data;
                    main_valid <= 1'b1;
                end else begin
                    main_valid <= 1'b0;
                end
            end else begin
                if (!main_valid && s_valid && s_ready) begin
                    main_data  <= s_data;
                    main_valid <= 1'b1;
                end else if (main_valid && s_valid && s_ready) begin
                    skid_data  <= s_data;
                    skid_valid <= 1'b1;
                end
            end
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 2. 128-bit 2D Row-Strided AXI4 Read-Only Master (HP0 Wgt/Cmd & HP1 Din)
// -----------------------------------------------------------------------------
module rtdetr_v3_axi_rd_master #(
    parameter int MAX_BURST       = 64,
    parameter int MAX_OUTSTANDING = 8
) (
    input  logic         clk,
    input  logic         rst_n,          // HARD aresetn ONLY!

    // Quiesce-Drain control (soft reset / watchdog)
    input  logic         quiesce_req,
    output logic         quiesced,

    // Transfer command
    input  logic         cmd_start,
    input  logic [39:0]  cmd_base_addr,
    input  logic [19:0]  cmd_row_beats,
    input  logic [15:0]  cmd_row_stride_beats,
    input  logic [11:0]  cmd_num_rows,
    input  logic         cmd_up2x_v,

    output logic         busy,
    output logic         err_resp_pulse,
    output logic [7:0]   dbg_ar_inflight,

    // Internal 128-bit stream output
    output logic [127:0] out_tdata,
    output logic         out_tvalid,
    input  logic         out_tready,
    output logic         out_tlast,

    // External 128-bit AXI4 Read-Only Master (ID_WIDTH=1, ADDR_WIDTH=40)
    output logic [0:0]   m_axi_arid,
    output logic [39:0]  m_axi_araddr,
    output logic [7:0]   m_axi_arlen,
    output logic [2:0]   m_axi_arsize,
    output logic [1:0]   m_axi_arburst,
    output logic [0:0]   m_axi_arlock,
    output logic [3:0]   m_axi_arcache,
    output logic [2:0]   m_axi_arprot,
    output logic [3:0]   m_axi_arqos,
    output logic         m_axi_arvalid,
    input  logic         m_axi_arready,

    input  logic [0:0]   m_axi_rid,
    input  logic [127:0] m_axi_rdata,
    input  logic [1:0]   m_axi_rresp,
    input  logic         m_axi_rlast,
    input  logic         m_axi_rvalid,
    output logic         m_axi_rready
);
    // Static AXI4 tie-offs
    assign m_axi_arid    = 1'b0;
    assign m_axi_arsize  = 3'b100;  // 16 bytes/beat
    assign m_axi_arburst = 2'b01;   // INCR
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011; // Normal Non-cacheable Bufferable
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'b0000;

    // AR Skid Buffer (48b = {araddr[39:0], arlen[7:0]})
    logic [47:0] ar_s_data, ar_m_data;
    logic        ar_s_valid, ar_s_ready, ar_skid_empty;

    rtdetr_v3_skid_buf #(.WIDTH(48)) u_ar_skid (
        .clk     (clk),
        .rst_n   (rst_n),
        .s_data  (ar_s_data),
        .s_valid (ar_s_valid),
        .s_ready (ar_s_ready),
        .m_data  (ar_m_data),
        .m_valid (m_axi_arvalid),
        .m_ready (m_axi_arready),
        .empty   (ar_skid_empty)
    );
    assign m_axi_araddr = ar_m_data[47:8];
    assign m_axi_arlen  = ar_m_data[7:0];

    // R Skid Buffer (131b = {rlast, rresp[1:0], rdata[127:0]})
    logic [130:0] r_s_data, r_m_data;
    logic         r_m_valid, r_m_ready, r_skid_empty;

    assign r_s_data = {m_axi_rlast, m_axi_rresp, m_axi_rdata};
    rtdetr_v3_skid_buf #(.WIDTH(131)) u_r_skid (
        .clk     (clk),
        .rst_n   (rst_n),
        .s_data  (r_s_data),
        .s_valid (m_axi_rvalid),
        .s_ready (m_axi_rready),
        .m_data  (r_m_data),
        .m_valid (r_m_valid),
        .m_ready (r_m_ready),
        .empty   (r_skid_empty)
    );

    wire [127:0] r_pop_data = r_m_data[127:0];
    wire [1:0]   r_pop_resp = r_m_data[129:128];
    wire         r_pop_last = r_m_data[130];

    // AR Generator State
    logic        ar_active;
    logic [39:0] row_base_addr, cur_addr;
    logic [19:0] row_beats_cfg, rem_row_beats;
    logic [19:0] row_stride_cfg;
    logic [11:0] rem_rows;
    logic        up2x_v_cfg, rep_phase;

    // Outstanding transaction counters (both external AXI boundary & skid-inclusive!)
    // Zero-DSP row/beat receiver tracker (no 20x12 multiplier!)
    logic [7:0]  ext_ar_inflight;
    logic [7:0]  tot_ar_inflight;
    logic [19:0] r_rem_row_beats;
    logic [12:0] r_rem_rows;
    wire         r_active = (r_rem_rows != 13'd0);

    // 4KB Boundary Auto-Split combinational calc (registered into u_ar_skid!)
    logic [8:0]  beats_to_4k, cap_burst, burst_beats;
    always_comb begin
        beats_to_4k = 9'd256 - {1'b0, cur_addr[11:4]};
        cap_burst   = (beats_to_4k > MAX_BURST[8:0]) ? MAX_BURST[8:0] : beats_to_4k;
        burst_beats = (rem_row_beats < {11'd0, cap_burst}) ? rem_row_beats[8:0] : cap_burst;
    end

    wire can_push_ar = ar_active && !quiesce_req && ar_s_ready
                       && (tot_ar_inflight < MAX_OUTSTANDING[7:0]);
    assign ar_s_valid = can_push_ar;
    assign ar_s_data  = {cur_addr[39:4], 4'b0000, burst_beats[7:0] - 8'd1};

    // R stream output (suppressed and force-drained during quiesce_req!)
    assign out_tdata  = r_pop_data;
    assign out_tvalid = r_m_valid && !quiesce_req && r_active;
    assign out_tlast  = (r_rem_rows == 13'd1) && (r_rem_row_beats == 20'd1);
    assign r_m_ready  = quiesce_req ? 1'b1 : (out_tready && r_active);

    // Status & debug
    assign dbg_ar_inflight = ext_ar_inflight;
    assign quiesced        = !ar_active && ar_skid_empty && (ext_ar_inflight == 8'd0) && r_skid_empty;
    assign busy            = ar_active || !ar_skid_empty || (ext_ar_inflight != 8'd0) || r_active;

    wire ext_ar_hs   = m_axi_arvalid && m_axi_arready;
    wire ext_rlast   = m_axi_rvalid && m_axi_rready && m_axi_rlast;
    wire int_ar_push = ar_s_valid && ar_s_ready;
    wire int_rlast   = r_m_valid && r_m_ready && r_pop_last;
    wire out_beat_hs = out_tvalid && out_tready;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ar_active       <= 1'b0;
            row_base_addr   <= 40'd0;
            cur_addr        <= 40'd0;
            row_beats_cfg   <= 20'd0;
            rem_row_beats   <= 20'd0;
            row_stride_cfg  <= 20'd0;
            rem_rows        <= 12'd0;
            up2x_v_cfg      <= 1'b0;
            rep_phase       <= 1'b0;
            ext_ar_inflight <= 8'd0;
            tot_ar_inflight <= 8'd0;
            r_rem_row_beats <= 20'd0;
            r_rem_rows      <= 13'd0;
            err_resp_pulse  <= 1'b0;
        end else begin
            err_resp_pulse <= 1'b0;

            // External AXI4 outstanding AR counter (tracks true PS8 HP state!)
            case ({ext_ar_hs, ext_rlast})
                2'b10: ext_ar_inflight <= ext_ar_inflight + 8'd1;
                2'b01: ext_ar_inflight <= ext_ar_inflight - 8'd1;
                default: ;
            endcase

            // Total AR counter (including AR skid + R skid)
            case ({int_ar_push, int_rlast})
                2'b10: tot_ar_inflight <= tot_ar_inflight + 8'd1;
                2'b01: tot_ar_inflight <= tot_ar_inflight - 8'd1;
                default: ;
            endcase

            // Latch RRESP error on any non-OKAY beat
            if (r_m_valid && r_m_ready && (r_pop_resp != 2'b00)) begin
                err_resp_pulse <= 1'b1;
            end

            // Remaining R rows/beats tracker
            if (quiesce_req) begin
                ar_active       <= 1'b0;
                r_rem_row_beats <= 20'd0;
                r_rem_rows      <= 13'd0;
            end else begin
                if (out_beat_hs) begin
                    if (r_rem_row_beats > 20'd1) begin
                        r_rem_row_beats <= r_rem_row_beats - 20'd1;
                    end else if (r_rem_rows > 13'd1) begin
                        r_rem_row_beats <= row_beats_cfg;
                        r_rem_rows      <= r_rem_rows - 13'd1;
                    end else begin
                        r_rem_row_beats <= 20'd0;
                        r_rem_rows      <= 13'd0;
                    end
                end

                if (!busy && cmd_start && (cmd_row_beats != 20'd0) && (cmd_num_rows != 12'd0)) begin
                    logic [19:0] eff_stride;
                    eff_stride      = (cmd_row_stride_beats == 16'd0) ? cmd_row_beats : {4'd0, cmd_row_stride_beats};
                    ar_active       <= 1'b1;
                    row_base_addr   <= {cmd_base_addr[39:4], 4'b0000};
                    cur_addr        <= {cmd_base_addr[39:4], 4'b0000};
                    row_beats_cfg   <= cmd_row_beats;
                    rem_row_beats   <= cmd_row_beats;
                    row_stride_cfg  <= eff_stride;
                    rem_rows        <= cmd_num_rows;
                    up2x_v_cfg      <= cmd_up2x_v;
                    rep_phase       <= 1'b0;
                    r_rem_row_beats <= cmd_row_beats;
                    r_rem_rows      <= cmd_up2x_v ? {cmd_num_rows, 1'b0} : {1'b0, cmd_num_rows};
                end else if (int_ar_push) begin
                    if (rem_row_beats > {11'd0, burst_beats}) begin
                        rem_row_beats <= rem_row_beats - {11'd0, burst_beats};
                        cur_addr      <= cur_addr + {27'd0, burst_beats, 4'b0000};
                    end else begin
                        // End of current row transfer
                        if (up2x_v_cfg && !rep_phase) begin
                            // Repeat the exact same source row a second time!
                            rep_phase     <= 1'b1;
                            cur_addr      <= row_base_addr;
                            rem_row_beats <= row_beats_cfg;
                        end else begin
                            rep_phase <= 1'b0;
                            if (rem_rows > 12'd1) begin
                                logic [39:0] nxt_row_addr;
                                nxt_row_addr  = row_base_addr + {16'd0, row_stride_cfg, 4'b0000};
                                row_base_addr <= nxt_row_addr;
                                cur_addr      <= nxt_row_addr;
                                rem_row_beats <= row_beats_cfg;
                                rem_rows      <= rem_rows - 12'd1;
                            end else begin
                                ar_active     <= 1'b0;
                                rem_row_beats <= 20'd0;
                                rem_rows      <= 12'd0;
                            end
                        end
                    end
                end
            end
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 3. 128-bit 2D Row-Strided AXI4 Write-Only Master (HP2 Dout)
//    - Exact fifo_lvl >= committed_w_beats + burst_beats AW gate (0 W bubbles!)
//    - Exact BVALID&&BREADY completion barrier (b_inflight == 0)
//    - Deadlock-proof Quiesce-Drain pads WSTRB=16'h0000 to WLAST=1 for all AWs
// -----------------------------------------------------------------------------
module rtdetr_v3_axi_wr_master #(
    parameter int MAX_BURST       = 64,
    parameter int MAX_OUTSTANDING = 8
) (
    input  logic         clk,
    input  logic         rst_n,          // HARD aresetn ONLY!

    // Quiesce-Drain control (soft reset / watchdog)
    input  logic         quiesce_req,
    output logic         quiesced,

    // Transfer command
    input  logic         cmd_start,
    input  logic [39:0]  cmd_base_addr,
    input  logic [19:0]  cmd_row_beats,
    input  logic [15:0]  cmd_row_stride_beats,
    input  logic [11:0]  cmd_num_rows,

    output logic         busy,
    output logic         err_resp_pulse,
    output logic [7:0]   dbg_aw_inflight,
    output logic [7:0]   dbg_b_inflight,

    // Input 128-bit stream from u_out_axis_fifo + local fifo_lvl counter
    input  logic [127:0] in_tdata,
    input  logic         in_tvalid,
    output logic         in_tready,
    input  logic [9:0]   fifo_lvl,
    input  logic         all_pushed,

    // External 128-bit AXI4 Write-Only Master (ID_WIDTH=1, ADDR_WIDTH=40)
    output logic [0:0]   m_axi_awid,
    output logic [39:0]  m_axi_awaddr,
    output logic [7:0]   m_axi_awlen,
    output logic [2:0]   m_axi_awsize,
    output logic [1:0]   m_axi_awburst,
    output logic [0:0]   m_axi_awlock,
    output logic [3:0]   m_axi_awcache,
    output logic [2:0]   m_axi_awprot,
    output logic [3:0]   m_axi_awqos,
    output logic         m_axi_awvalid,
    input  logic         m_axi_awready,

    output logic [127:0] m_axi_wdata,
    output logic [15:0]  m_axi_wstrb,
    output logic         m_axi_wlast,
    output logic         m_axi_wvalid,
    input  logic         m_axi_wready,

    input  logic [0:0]   m_axi_bid,
    input  logic [1:0]   m_axi_bresp,
    input  logic         m_axi_bvalid,
    output logic         m_axi_bready
);
    // Static AXI4 tie-offs
    assign m_axi_awid    = 1'b0;
    assign m_axi_awsize  = 3'b100;  // 16 bytes/beat
    assign m_axi_awburst = 2'b01;   // INCR
    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011; // Normal Non-cacheable Bufferable
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'b0000;
    assign m_axi_bready  = 1'b1;    // Always ready to accept B responses!

    // AW Skid Buffer (48b = {awaddr[39:0], awlen[7:0]})
    logic [47:0] aw_s_data, aw_m_data;
    logic        aw_s_valid, aw_s_ready, aw_skid_empty;

    rtdetr_v3_skid_buf #(.WIDTH(48)) u_aw_skid (
        .clk     (clk),
        .rst_n   (rst_n),
        .s_data  (aw_s_data),
        .s_valid (aw_s_valid),
        .s_ready (aw_s_ready),
        .m_data  (aw_m_data),
        .m_valid (m_axi_awvalid),
        .m_ready (m_axi_awready),
        .empty   (aw_skid_empty)
    );
    assign m_axi_awaddr = aw_m_data[47:8];
    assign m_axi_awlen  = aw_m_data[7:0];

    // W Skid Buffer (145b = {wlast, wstrb[15:0], wdata[127:0]})
    logic [144:0] w_s_data, w_m_data;
    logic         w_s_valid, w_s_ready, w_skid_empty;

    rtdetr_v3_skid_buf #(.WIDTH(145)) u_w_skid (
        .clk     (clk),
        .rst_n   (rst_n),
        .s_data  (w_s_data),
        .s_valid (w_s_valid),
        .s_ready (w_s_ready),
        .m_data  (w_m_data),
        .m_valid (m_axi_wvalid),
        .m_ready (m_axi_wready),
        .empty   (w_skid_empty)
    );
    assign m_axi_wdata = w_m_data[127:0];
    assign m_axi_wstrb = w_m_data[143:128];
    assign m_axi_wlast = w_m_data[144];

    // Small 8-entry registered AW->W burst-length queue (guarantees 1:1 AW:W even under quiesce!)
    logic [6:0] len_q [8];
    logic [2:0] len_q_wptr, len_q_rptr;
    logic [3:0] len_q_cnt;
    wire        len_q_empty = (len_q_cnt == 4'd0);
    wire        len_q_full  = (len_q_cnt == 4'd8);
    wire [6:0]  len_q_head  = len_q[len_q_rptr];

    // AW Generator State
    logic        aw_active;
    logic [39:0] row_base_addr, cur_addr;
    logic [19:0] row_beats_cfg, rem_row_beats;
    logic [19:0] row_stride_cfg;
    logic [11:0] rem_rows;

    // W Generator State
    logic        w_burst_active;
    logic [6:0]  w_rem_beats;

    // Exact beat-commitment & outstanding B counters
    logic [10:0] committed_w_beats; // Beats promised to issued AWs not yet popped from u_out_axis_fifo
    logic [7:0]  ext_b_inflight;    // External AW accepted minus B accepted
    logic [7:0]  tot_b_inflight;    // Internal AW pushed minus B accepted

    // 4KB Boundary Auto-Split
    logic [8:0]  beats_to_4k, cap_burst, burst_beats;
    always_comb begin
        beats_to_4k = 9'd256 - {1'b0, cur_addr[11:4]};
        cap_burst   = (beats_to_4k > MAX_BURST[8:0]) ? MAX_BURST[8:0] : beats_to_4k;
        burst_beats = (rem_row_beats < {11'd0, cap_burst}) ? rem_row_beats[8:0] : cap_burst;
    end

    // Zero-W-bubble AW gate: ONLY issue AW when ALL burst_beats are already in u_out_axis_fifo!
    wire [10:0] needed_lvl = committed_w_beats + {2'd0, burst_beats};
    wire        fifo_ready_for_aw = ({1'b0, fifo_lvl} >= needed_lvl);

    wire can_push_aw = aw_active && !quiesce_req && aw_s_ready && !len_q_full
                       && (tot_b_inflight < MAX_OUTSTANDING[7:0])
                       && (fifo_ready_for_aw || (all_pushed && ({1'b0, fifo_lvl} >= needed_lvl)));

    assign aw_s_valid = can_push_aw;
    assign aw_s_data  = {cur_addr[39:4], 4'b0000, burst_beats[7:0] - 8'd1};

    // W Sender combinational handshake
    wire w_start_from_q = !w_burst_active && !len_q_empty;
    wire w_send_normal  = w_burst_active && !quiesce_req && in_tvalid && w_s_ready;
    wire w_send_quiesce = w_burst_active &&  quiesce_req && w_s_ready;
    wire w_push         = w_send_normal || w_send_quiesce;

    assign in_tready = w_send_normal;
    assign w_s_valid = w_push;
    assign w_s_data  = quiesce_req
                     ? {(w_rem_beats == 7'd1), 16'h0000, 128'd0}
                     : {(w_rem_beats == 7'd1), 16'hFFFF, in_tdata};

    // Status & debug
    wire ext_aw_hs   = m_axi_awvalid && m_axi_awready;
    wire ext_b_hs    = m_axi_bvalid && m_axi_bready;
    wire int_aw_push = aw_s_valid && aw_s_ready;

    assign dbg_aw_inflight = {4'd0, len_q_cnt} + {7'd0, w_burst_active};
    assign dbg_b_inflight  = ext_b_inflight;

    assign quiesced = !aw_active && aw_skid_empty && !w_burst_active && len_q_empty
                      && w_skid_empty && (ext_b_inflight == 8'd0) && (tot_b_inflight == 8'd0);
    assign busy     = !quiesced;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            aw_active         <= 1'b0;
            row_base_addr     <= 40'd0;
            cur_addr          <= 40'd0;
            row_beats_cfg     <= 20'd0;
            rem_row_beats     <= 20'd0;
            row_stride_cfg    <= 20'd0;
            rem_rows          <= 12'd0;
            len_q_wptr        <= 3'd0;
            len_q_rptr        <= 3'd0;
            len_q_cnt         <= 4'd0;
            w_burst_active    <= 1'b0;
            w_rem_beats       <= 7'd0;
            committed_w_beats <= 11'd0;
            ext_b_inflight    <= 8'd0;
            tot_b_inflight    <= 8'd0;
            err_resp_pulse    <= 1'b0;
        end else begin
            err_resp_pulse <= 1'b0;

            // External AW/B outstanding counter
            case ({ext_aw_hs, ext_b_hs})
                2'b10: ext_b_inflight <= ext_b_inflight + 8'd1;
                2'b01: ext_b_inflight <= ext_b_inflight - 8'd1;
                default: ;
            endcase

            // Total AW/B outstanding counter
            case ({int_aw_push, ext_b_hs})
                2'b10: tot_b_inflight <= tot_b_inflight + 8'd1;
                2'b01: tot_b_inflight <= tot_b_inflight - 8'd1;
                default: ;
            endcase

            if (ext_b_hs && (m_axi_bresp != 2'b00)) begin
                err_resp_pulse <= 1'b1;
            end

            // AW->W length queue push/pop
            if (int_aw_push) begin
                len_q[len_q_wptr] <= burst_beats[6:0];
                len_q_wptr        <= len_q_wptr + 3'd1;
            end
            if (w_start_from_q) begin
                w_burst_active <= 1'b1;
                w_rem_beats    <= len_q_head;
                len_q_rptr     <= len_q_rptr + 3'd1;
            end else if (w_push) begin
                if (w_rem_beats == 7'd1) begin
                    w_burst_active <= 1'b0;
                    w_rem_beats    <= 7'd0;
                end else begin
                    w_rem_beats <= w_rem_beats - 7'd1;
                end
            end
            case ({int_aw_push, w_start_from_q})
                2'b10: len_q_cnt <= len_q_cnt + 4'd1;
                2'b01: len_q_cnt <= len_q_cnt - 4'd1;
                default: ;
            endcase

            // Committed W beat tracker (resets cleanly to 0 during quiesce!)
            if (quiesce_req) begin
                aw_active         <= 1'b0;
                committed_w_beats <= 11'd0;
            end else begin
                logic [10:0] nxt_comm;
                nxt_comm = committed_w_beats;
                if (int_aw_push)   nxt_comm = nxt_comm + {2'd0, burst_beats};
                if (w_send_normal) nxt_comm = nxt_comm - 11'd1;
                committed_w_beats <= nxt_comm;

                if (!busy && cmd_start && (cmd_row_beats != 20'd0) && (cmd_num_rows != 12'd0)) begin
                    logic [19:0] eff_stride;
                    eff_stride     = (cmd_row_stride_beats == 16'd0) ? cmd_row_beats : {4'd0, cmd_row_stride_beats};
                    aw_active      <= 1'b1;
                    row_base_addr  <= {cmd_base_addr[39:4], 4'b0000};
                    cur_addr       <= {cmd_base_addr[39:4], 4'b0000};
                    row_beats_cfg  <= cmd_row_beats;
                    rem_row_beats  <= cmd_row_beats;
                    row_stride_cfg <= eff_stride;
                    rem_rows       <= cmd_num_rows;
                end else if (int_aw_push) begin
                    if (rem_row_beats > {11'd0, burst_beats}) begin
                        rem_row_beats <= rem_row_beats - {11'd0, burst_beats};
                        cur_addr      <= cur_addr + {27'd0, burst_beats, 4'b0000};
                    end else if (rem_rows > 12'd1) begin
                        logic [39:0] nxt_row_addr;
                        nxt_row_addr  = row_base_addr + {16'd0, row_stride_cfg, 4'b0000};
                        row_base_addr <= nxt_row_addr;
                        cur_addr      <= nxt_row_addr;
                        rem_row_beats <= row_beats_cfg;
                        rem_rows      <= rem_rows - 12'd1;
                    end else begin
                        aw_active     <= 1'b0;
                        rem_row_beats <= 20'd0;
                        rem_rows      <= 12'd0;
                    end
                end
            end
        end
    end
endmodule
