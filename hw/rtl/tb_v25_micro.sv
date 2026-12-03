// =============================================================================
// tb_v25_micro.sv
// 7-Scenario Real-Weight Bit-Exact xsim Testbench for V2.5 B1-b (250/500 MHz)
// Tests:
//   S1: dsp48e2_cascade_chain (8-deep PCOUT->PCIN @ 500MHz, +-127x+-127 corners)
//   S2: pe_tile_core_v2 conv1_1 (Dense W8, |bias|=1.56e9 via 1-DSP C[47:0], ReLU)
//   S3: pe_tile_core_v2 res0.b0.short (2:4 W4, k_iters=4 < 8 back-to-back w/ req_stall!)
//   S4: pe_tile_core_v2 lateral_convs.0 (2:4 W4 + XPM TDPRAM SiLU LUT READ_LATENCY=2)
//   S5: pe_tile_core_v2 enc_score_head (Dense W8 + out_i16_en=1 INT16 +-32767 bypass!)
//   S6: vec_post_unit LFM DW7x7 (real dw_conv.0 49 taps + 48b C) & GATE_MUL
//   S7: vec_post_unit DUAL_SCALE_RES_ADD (Linear + ReLU), 3x3 MaxPool & 2x2 AvgPool
// =============================================================================
`timescale 1ns / 1ps

module tb_v25_micro;

    // Zero-delta phase-aligned 250 MHz (clk_1x_s) & 500 MHz (clk_2x_s), matching BUFGCE_DIV(1)/(2)!
    logic [1:0] clk_cnt = 2'd0;
    always #1.0 clk_cnt = clk_cnt + 2'd1;
    wire clk_2x_s = clk_cnt[0];
    wire clk_1x_s = (clk_cnt == 2'd1) || (clk_cnt == 2'd2);

    logic rst_1x_n = 1'b0;
    logic rst_2x_n = 1'b0;

    // =========================================================================
    // DUT 1: Standalone 8-deep PCOUT->PCIN DSP48E2 Cascade Chain
    // =========================================================================
    logic signed [7:0] c_a0 [8], c_a1 [8], c_w [8];
    logic [47:0]       c_p_out;

    dsp48e2_cascade_chain #(.DEPTH(8)) u_dut_chain (
        .clk_2x   (clk_2x_s),
        .rst_2x_n (rst_2x_n),
        .a0       (c_a0),
        .a1       (c_a1),
        .w        (c_w),
        .p_out    (c_p_out)
    );

    // =========================================================================
    // DUT 2: V2.5 B1-b Double-Pumped PE Core (PP_PHYS=4 -> 512 MAC + 32 Requant DSP)
    // =========================================================================
    logic               pe_sp, pe_vld, pe_clr, pe_cmt, pe_i16, pe_stall;
    logic [1:0]         pe_actm;
    logic signed [7:0]  pe_act  [8][16];
    logic [7:0]         pe_wlo  [4][32];
    logic [7:0]         pe_whi  [4][32];
    logic [2:0]         pe_idx  [4][32];
    logic signed [47:0] pe_c48  [32];
    logic signed [15:0] pe_mult [32];
    logic [4:0]         pe_sh   [32];
    logic               lut_we;
    logic [7:0]         lut_wa;
    logic signed [7:0]  lut_wd;
    logic               pe_ovld;
    logic [3:0]         pe_obeat;
    logic [127:0]       pe_oword [2];

    pe_tile_core_v2 #(
        .PP_PHYS            (4),
        .OCP                (32),
        .ICP_NZ             (8),
        .STAGGER_W_INTERNAL (1)
    ) u_dut_pe (
        .clk_1x       (clk_1x_s),
        .rst_1x_n     (rst_1x_n),
        .clk_2x       (clk_2x_s),
        .rst_2x_n     (rst_2x_n),
        .sparse_en    (pe_sp),
        .act_mode     (pe_actm),
        .out_i16_en   (pe_i16),
        .valid_in     (pe_vld),
        .acc_clear    (pe_clr),
        .acc_commit   (pe_cmt),
        .req_stall    (pe_stall),
        .act_in       (pe_act),
        .w_lo_in      (pe_wlo),
        .w_hi_in      (pe_whi),
        .idx3_in      (pe_idx),
        .c48_in       (pe_c48),
        .mult_in      (pe_mult),
        .shift_in     (pe_sh),
        .lut_wr_en    (lut_we),
        .lut_wr_addr  (lut_wa),
        .lut_wr_data  (lut_wd),
        .out_valid    (pe_ovld),
        .out_beat_idx (pe_obeat),
        .out_word     (pe_oword)
    );

    // =========================================================================
    // DUT 3: 16-DSP Unified Vector Post-Processing Unit
    // =========================================================================
    logic [1:0]         v_mode;
    logic               v_sub, v_vld, v_clr, v_cmt, v_ovld;
    logic signed [7:0]  v_ina [16], v_inb [16], v_out [16];
    logic signed [47:0] v_c48 [16];
    logic signed [15:0] v_ma  [16], v_mb [16];
    logic [4:0]         v_sh  [16];

    vec_post_unit #(.LANES(16)) u_dut_vec (
        .clk       (clk_1x_s),
        .rst_n     (rst_1x_n),
        .op_mode   (v_mode),
        .sub_op    (v_sub),
        .valid_in  (v_vld),
        .acc_clear (v_clr),
        .acc_commit(v_cmt),
        .in_a      (v_ina),
        .in_b      (v_inb),
        .c48_in    (v_c48),
        .mult_a    (v_ma),
        .mult_b    (v_mb),
        .shift_in  (v_sh),
        .valid_out (v_ovld),
        .data_out  (v_out)
    );

    // Hex memories loaded from real weights_hw_v2.bin slices by run_micro_sim_v25.py
    logic [7:0]  s2_act   [0:9*8*16 - 1];
    logic [7:0]  s2_wlo   [0:9*128 - 1];
    logic [7:0]  s2_whi   [0:9*128 - 1];
    logic [63:0] s2_c48   [0:31];
    logic [15:0] s2_mult  [0:31];
    logic [7:0]  s2_sh    [0:31];
    logic [7:0]  s2_exp   [0:8*32 - 1];

    logic [7:0]  s3_act   [0:2*4*8*16 - 1];
    logic [7:0]  s3_wb    [0:4*128 - 1];
    logic [7:0]  s3_ib    [0:4*128 - 1];
    logic [63:0] s3_c48   [0:31];
    logic [15:0] s3_mult  [0:31];
    logic [7:0]  s3_sh    [0:31];
    logic [7:0]  s3_exp   [0:2*8*32 - 1];

    logic [7:0]  s4_act   [0:16*8*16 - 1];
    logic [7:0]  s4_wb    [0:16*128 - 1];
    logic [7:0]  s4_ib    [0:16*128 - 1];
    logic [63:0] s4_c48   [0:31];
    logic [15:0] s4_mult  [0:31];
    logic [7:0]  s4_sh    [0:31];
    logic [7:0]  s4_lut   [0:255];
    logic [7:0]  s4_exp   [0:8*32 - 1];

    logic [7:0]  s5_act   [0:32*8*16 - 1];
    logic [7:0]  s5_wlo   [0:32*128 - 1];
    logic [7:0]  s5_whi   [0:32*128 - 1];
    logic [63:0] s5_c48   [0:31];
    logic [15:0] s5_mult  [0:31];
    logic [7:0]  s5_sh    [0:31];
    logic [15:0] s5_exp   [0:8*32 - 1];

    logic [7:0]  s6_dw_a  [0:49*16 - 1];
    logic [7:0]  s6_dw_w  [0:49*16 - 1];
    logic [63:0] s6_dw_c  [0:15];
    logic [15:0] s6_dw_m  [0:15];
    logic [7:0]  s6_dw_s  [0:15];
    logic [7:0]  s6_dw_e  [0:15];

    int total_errs = 0;

    // Helper: capture INT8 PE output tile (8 beats x 2 words x 16 bytes = 256 bytes)
    logic signed [7:0] cap_i8  [8][32];
    logic signed [15:0] cap_i16 [8][32];

    task automatic capture_pe_int8(output int got_beats);
        int b_cnt = 0;
        int wait_c = 0;
        while (b_cnt < 8 && wait_c < 80) begin
            @(posedge clk_1x_s);
            if (pe_ovld) begin
                int px_grp = int'(pe_obeat[2:1]);
                int oc_hlf = int'(pe_obeat[0]);
                for (int lp = 0; lp < 2; lp++) begin
                    for (int lc = 0; lc < 16; lc++) begin
                        cap_i8[px_grp * 2 + lp][oc_hlf * 16 + lc] = $signed(pe_oword[lp][8*lc +: 8]);
                    end
                end
                b_cnt++;
            end
            wait_c++;
        end
        got_beats = b_cnt;
    endtask

    task automatic capture_pe_int16(output int got_beats);
        int b_cnt = 0;
        int wait_c = 0;
        while (b_cnt < 16 && wait_c < 100) begin
            @(posedge clk_1x_s);
            if (pe_ovld) begin
                int p_idx  = int'(pe_obeat[3:1]);
                int oc_hlf = int'(pe_obeat[0]);
                for (int lc = 0; lc < 8; lc++) begin
                    cap_i16[p_idx][oc_hlf * 16 + lc]     = $signed(pe_oword[0][16*lc +: 16]);
                    cap_i16[p_idx][oc_hlf * 16 + 8 + lc] = $signed(pe_oword[1][16*lc +: 16]);
                end
                b_cnt++;
            end
            wait_c++;
        end
        got_beats = b_cnt;
    endtask

    initial begin
        $readmemh("s2_act.hex",  s2_act);  $readmemh("s2_wlo.hex",  s2_wlo);  $readmemh("s2_whi.hex", s2_whi);
        $readmemh("s2_c48.hex",  s2_c48);  $readmemh("s2_mult.hex", s2_mult); $readmemh("s2_sh.hex",  s2_sh);  $readmemh("s2_exp.hex", s2_exp);

        $readmemh("s3_act.hex",  s3_act);  $readmemh("s3_wb.hex",   s3_wb);   $readmemh("s3_ib.hex",  s3_ib);
        $readmemh("s3_c48.hex",  s3_c48);  $readmemh("s3_mult.hex", s3_mult); $readmemh("s3_sh.hex",  s3_sh);  $readmemh("s3_exp.hex", s3_exp);

        $readmemh("s4_act.hex",  s4_act);  $readmemh("s4_wb.hex",   s4_wb);   $readmemh("s4_ib.hex",  s4_ib);
        $readmemh("s4_c48.hex",  s4_c48);  $readmemh("s4_mult.hex", s4_mult); $readmemh("s4_sh.hex",  s4_sh);
        $readmemh("s4_lut.hex",  s4_lut);  $readmemh("s4_exp.hex",  s4_exp);

        $readmemh("s5_act.hex",  s5_act);  $readmemh("s5_wlo.hex",  s5_wlo);  $readmemh("s5_whi.hex", s5_whi);
        $readmemh("s5_c48.hex",  s5_c48);  $readmemh("s5_mult.hex", s5_mult); $readmemh("s5_sh.hex",  s5_sh);  $readmemh("s5_exp.hex", s5_exp);

        $readmemh("s6_dw_a.hex", s6_dw_a); $readmemh("s6_dw_w.hex", s6_dw_w);
        $readmemh("s6_dw_c.hex", s6_dw_c); $readmemh("s6_dw_m.hex", s6_dw_m); $readmemh("s6_dw_s.hex", s6_dw_s); $readmemh("s6_dw_e.hex", s6_dw_e);

        // Initialize defaults
        pe_sp = 0; pe_vld = 0; pe_clr = 0; pe_cmt = 0; pe_i16 = 0; pe_actm = 0;
        lut_we = 0; lut_wa = 0; lut_wd = 0;
        v_mode = 0; v_sub = 0; v_vld = 0; v_clr = 0; v_cmt = 0;
        for (int i = 0; i < 8; i++) begin c_a0[i] = 0; c_a1[i] = 0; c_w[i] = 0; end
        for (int p = 0; p < 8; p++) for (int c = 0; c < 16; c++) pe_act[p][c] = 0;
        for (int g = 0; g < 4; g++) for (int o = 0; o < 32; o++) begin pe_wlo[g][o] = 0; pe_whi[g][o] = 0; pe_idx[g][o] = 0; end
        for (int o = 0; o < 32; o++) begin pe_c48[o] = 0; pe_mult[o] = 0; pe_sh[o] = 0; end
        for (int i = 0; i < 16; i++) begin v_ina[i] = 0; v_inb[i] = 0; v_c48[i] = 0; v_ma[i] = 0; v_mb[i] = 0; v_sh[i] = 0; end

        // Hold reset >100ns so Xilinx glbl.GSR deasserts cleanly!
        repeat (35) @(posedge clk_1x_s);
        @(negedge clk_1x_s);
        rst_1x_n = 1'b1;
        rst_2x_n = 1'b1;
        repeat (6) @(posedge clk_1x_s);

        // ---------------------------------------------------------------------
        // SCENARIO 1: 8-Deep PCOUT->PCIN Cascade @ 500 MHz (extreme +-127 corners)
        // ---------------------------------------------------------------------
        begin
            int s1_err = 0;
            // Drive 3 staggered 8-tap vectors: (+127,+127)*+127, (-127,+127)*+127, (-127,-127)*-127
            logic signed [7:0] va0 [3][8];
            logic signed [7:0] va1 [3][8];
            logic signed [7:0] vw  [3][8];
            int exp0 [3], exp1 [3];
            for (int t = 0; t < 3; t++) begin
                exp0[t] = 0; exp1[t] = 0;
                for (int k = 0; k < 8; k++) begin
                    va0[t][k] = (t == 0) ? 8'sd127  : ((t == 1) ? -8'sd127 : -8'sd127);
                    va1[t][k] = (t == 0) ? 8'sd127  : ((t == 1) ?  8'sd127 : -8'sd127);
                    vw[t][k]  = (t == 0) ? 8'sd127  : ((t == 1) ?  8'sd127 : -8'sd127);
                    exp0[t] += int'(va0[t][k]) * int'(vw[t][k]);
                    exp1[t] += int'(va1[t][k]) * int'(vw[t][k]);
                end
            end
            for (int cyc = 0; cyc < 22; cyc++) begin
                @(negedge clk_2x_s);
                for (int k = 0; k < 8; k++) begin
                    int idx = cyc - k;
                    if (idx >= 0 && idx < 3) begin
                        c_a0[k] = va0[idx][k]; c_a1[k] = va1[idx][k]; c_w[k] = vw[idx][k];
                    end else begin
                        c_a0[k] = 0; c_a1[k] = 0; c_w[k] = 0;
                    end
                end
                @(posedge clk_2x_s);
                if (cyc >= 11 && cyc < 14) begin
                    int t = cyc - 11;
                    int got0 = int'($signed(c_p_out[17:0]));
                    int got1 = int'($signed(c_p_out[35:18])) + int'(c_p_out[17]);
                    if (got0 != exp0[t] || got1 != exp1[t]) begin
                        $display("[S1 FAIL] t=%0d got=(%0d,%0d) exp=(%0d,%0d)", t, got0, got1, exp0[t], exp1[t]);
                        s1_err++;
                    end
                end
            end
            $display("[SCENARIO 1: 8-Deep PCOUT->PCIN +-127x+-127 @ 500MHz] errors=%0d", s1_err);
            total_errs += s1_err;
        end

        // ---------------------------------------------------------------------
        // SCENARIO 2: conv1_1 Real Weights (Dense W8, |bias|=1.56e9 -> C[47:0], ReLU)
        // ---------------------------------------------------------------------
        begin
            int s2_err = 0, got_b = 0;
            for (int o = 0; o < 32; o++) begin
                pe_c48[o]  = $signed(s2_c48[o][47:0]);
                pe_mult[o] = $signed(s2_mult[o]);
                pe_sh[o]   = s2_sh[o][4:0];
            end
            fork
                begin
                    for (int k = 0; k < 9; k++) begin
                        @(negedge clk_1x_s);
                        pe_sp = 1'b0; pe_actm = 2'd1; pe_i16 = 1'b0;
                        pe_vld = 1'b1; pe_clr = (k == 0); pe_cmt = (k == 8);
                        for (int p = 0; p < 8; p++)
                            for (int c = 0; c < 16; c++)
                                pe_act[p][c] = $signed(s2_act[(k*8 + p)*16 + c]);
                        for (int g = 0; g < 4; g++)
                            for (int o = 0; o < 32; o++) begin
                                pe_wlo[g][o] = s2_wlo[k*128 + g*32 + o];
                                pe_whi[g][o] = s2_whi[k*128 + g*32 + o];
                            end
                    end
                    @(negedge clk_1x_s);
                    pe_vld = 1'b0; pe_clr = 1'b0; pe_cmt = 1'b0;
                end
                capture_pe_int8(got_b);
            join
            if (got_b != 8) s2_err++;
            for (int p = 0; p < 8; p++)
                for (int o = 0; o < 32; o++) begin
                    logic signed [7:0] ev = $signed(s2_exp[p*32 + o]);
                    if (cap_i8[p][o] !== ev) begin
                        if (s2_err < 5) $display("[S2 FAIL] p=%0d oc=%0d got=%0d exp=%0d", p, o, cap_i8[p][o], ev);
                        s2_err++;
                    end
                end
            $display("[SCENARIO 2: conv1_1 Dense W8 |bias|=1.56e9 C48 ReLU (256 outs)] errors=%0d", s2_err);
            total_errs += s2_err;
            repeat (6) @(posedge clk_1x_s);
        end

        // ---------------------------------------------------------------------
        // SCENARIO 3: res0.b0.short Real Weights (2:4 W4, k_iters=4 < 8, 2 back-to-back tiles w/ req_stall!)
        // ---------------------------------------------------------------------
        begin
            int s3_err = 0, got_b0 = 0, got_b1 = 0;
            logic signed [7:0] t0_out [8][32];
            for (int o = 0; o < 32; o++) begin
                pe_c48[o]  = $signed(s3_c48[o][47:0]);
                pe_mult[o] = $signed(s3_mult[o]);
                pe_sh[o]   = s3_sh[o][4:0];
            end
            fork
                begin
                    for (int tile = 0; tile < 2; tile++) begin
                        for (int k = 0; k < 4; k++) begin
                            @(negedge clk_1x_s);
                            while (pe_stall) begin
                                pe_vld = 1'b0; pe_clr = 1'b0; pe_cmt = 1'b0;
                                @(negedge clk_1x_s);
                            end
                            pe_sp = 1'b1; pe_actm = 2'd0; pe_i16 = 1'b0;
                            pe_vld = 1'b1; pe_clr = (k == 0); pe_cmt = (k == 3);
                            for (int p = 0; p < 8; p++)
                                for (int c = 0; c < 16; c++)
                                    pe_act[p][c] = $signed(s3_act[((tile*4 + k)*8 + p)*16 + c]);
                            for (int g = 0; g < 4; g++)
                                for (int o = 0; o < 32; o++) begin
                                    pe_wlo[g][o] = s3_wb[k*128 + g*32 + o];
                                    pe_idx[g][o] = s3_ib[k*128 + g*32 + o][2:0];
                                end
                        end
                        // Small gap to let commit propagate before checking stall
                        @(negedge clk_1x_s);
                        pe_vld = 1'b0; pe_clr = 1'b0; pe_cmt = 1'b0;
                        repeat (4) @(negedge clk_1x_s);
                    end
                end
                begin
                    capture_pe_int8(got_b0);
                    for (int p = 0; p < 8; p++) for (int o = 0; o < 32; o++) t0_out[p][o] = cap_i8[p][o];
                    capture_pe_int8(got_b1);
                end
            join
            if (got_b0 != 8 || got_b1 != 8) s3_err++;
            for (int p = 0; p < 8; p++)
                for (int o = 0; o < 32; o++) begin
                    if (t0_out[p][o] !== $signed(s3_exp[p*32 + o])) s3_err++;
                    if (cap_i8[p][o] !== $signed(s3_exp[256 + p*32 + o])) s3_err++;
                end
            $display("[SCENARIO 3: res0.b0.short 2:4 W4 k=4 Back-to-Back req_stall (512 outs)] errors=%0d", s3_err);
            total_errs += s3_err;
            repeat (6) @(posedge clk_1x_s);
        end

        // ---------------------------------------------------------------------
        // SCENARIO 4: lateral_convs.0 Real Weights (2:4 W4 + XPM SiLU LUT READ_LATENCY=2)
        // ---------------------------------------------------------------------
        begin
            int s4_err = 0, got_b = 0;
            // Load 256-entry offset-binary SiLU LUT into XPM TDPRAMs
            for (int a = 0; a < 256; a++) begin
                @(negedge clk_1x_s);
                lut_we = 1'b1; lut_wa = a[7:0]; lut_wd = $signed(s4_lut[a]);
            end
            @(negedge clk_1x_s);
            lut_we = 1'b0;
            repeat (2) @(posedge clk_1x_s);

            for (int o = 0; o < 32; o++) begin
                pe_c48[o]  = $signed(s4_c48[o][47:0]);
                pe_mult[o] = $signed(s4_mult[o]);
                pe_sh[o]   = s4_sh[o][4:0];
            end
            fork
                begin
                    for (int k = 0; k < 16; k++) begin
                        @(negedge clk_1x_s);
                        pe_sp = 1'b1; pe_actm = 2'd2; pe_i16 = 1'b0;
                        pe_vld = 1'b1; pe_clr = (k == 0); pe_cmt = (k == 15);
                        for (int p = 0; p < 8; p++)
                            for (int c = 0; c < 16; c++)
                                pe_act[p][c] = $signed(s4_act[(k*8 + p)*16 + c]);
                        for (int g = 0; g < 4; g++)
                            for (int o = 0; o < 32; o++) begin
                                pe_wlo[g][o] = s4_wb[k*128 + g*32 + o];
                                pe_idx[g][o] = s4_ib[k*128 + g*32 + o][2:0];
                            end
                    end
                    @(negedge clk_1x_s);
                    pe_vld = 1'b0; pe_clr = 1'b0; pe_cmt = 1'b0;
                end
                capture_pe_int8(got_b);
            join
            if (got_b != 8) s4_err++;
            for (int p = 0; p < 8; p++)
                for (int o = 0; o < 32; o++) begin
                    if (cap_i8[p][o] !== $signed(s4_exp[p*32 + o])) begin
                        if (s4_err < 5) $display("[S4 FAIL] p=%0d oc=%0d got=%0d exp=%0d", p, o, cap_i8[p][o], $signed(s4_exp[p*32 + o]));
                        s4_err++;
                    end
                end
            $display("[SCENARIO 4: lateral_convs.0 2:4 W4 + XPM SiLU LAT=2 (256 outs)] errors=%0d", s4_err);
            total_errs += s4_err;
            repeat (6) @(posedge clk_1x_s);
        end

        // ---------------------------------------------------------------------
        // SCENARIO 5: enc_score_head Real Weights (Dense W8 + out_i16_en=1 INT16 +-32767!)
        // ---------------------------------------------------------------------
        begin
            int s5_err = 0, got_b = 0;
            for (int o = 0; o < 32; o++) begin
                pe_c48[o]  = $signed(s5_c48[o][47:0]);
                pe_mult[o] = $signed(s5_mult[o]);
                pe_sh[o]   = s5_sh[o][4:0];
            end
            fork
                begin
                    for (int k = 0; k < 32; k++) begin
                        @(negedge clk_1x_s);
                        pe_sp = 1'b0; pe_actm = 2'd0; pe_i16 = 1'b1;
                        pe_vld = 1'b1; pe_clr = (k == 0); pe_cmt = (k == 31);
                        for (int p = 0; p < 8; p++)
                            for (int c = 0; c < 16; c++)
                                pe_act[p][c] = $signed(s5_act[(k*8 + p)*16 + c]);
                        for (int g = 0; g < 4; g++)
                            for (int o = 0; o < 32; o++) begin
                                pe_wlo[g][o] = s5_wlo[k*128 + g*32 + o];
                                pe_whi[g][o] = s5_whi[k*128 + g*32 + o];
                            end
                    end
                    @(negedge clk_1x_s);
                    pe_vld = 1'b0; pe_clr = 1'b0; pe_cmt = 1'b0;
                end
                capture_pe_int16(got_b);
            join
            if (got_b != 16) s5_err++;
            for (int p = 0; p < 8; p++)
                for (int o = 0; o < 20; o++) begin
                    if (cap_i16[p][o] !== $signed(s5_exp[p*32 + o])) begin
                        if (s5_err < 5) $display("[S5 FAIL] p=%0d oc=%0d got=%0d exp=%0d", p, o, cap_i16[p][o], $signed(s5_exp[p*32 + o]));
                        s5_err++;
                    end
                end
            $display("[SCENARIO 5: enc_score_head Dense W8 INT16 Bypass (160 i16 outs)] errors=%0d", s5_err);
            total_errs += s5_err;
            repeat (6) @(posedge clk_1x_s);
        end

        // ---------------------------------------------------------------------
        // SCENARIO 6: vec_post_unit Real LFM DW7x7 (49 taps + 48b C) & GATE_MUL
        // ---------------------------------------------------------------------
        begin
            int s6_err = 0;
            for (int i = 0; i < 16; i++) begin
                v_c48[i] = $signed(s6_dw_c[i][47:0]);
                v_ma[i]  = $signed(s6_dw_m[i]);
                v_sh[i]  = s6_dw_s[i][4:0];
            end
            // 49 accumulation taps
            for (int tap = 0; tap < 49; tap++) begin
                @(negedge clk_1x_s);
                v_mode = 2'd1; v_sub = 1'b0; v_vld = 1'b1; v_clr = (tap == 0); v_cmt = 1'b0;
                for (int i = 0; i < 16; i++) begin
                    v_ina[i] = $signed(s6_dw_a[tap*16 + i]);
                    v_inb[i] = $signed(s6_dw_w[tap*16 + i]);
                end
            end
            // Wait 3 cycles for DSP P to finish tap 48 (v_vld=0 holds P!)
            @(negedge clk_1x_s); v_vld = 1'b0; v_clr = 1'b0;
            repeat (3) @(negedge clk_1x_s);
            // Issue requant commit beat
            v_vld = 1'b1; v_cmt = 1'b1;
            @(negedge clk_1x_s); v_vld = 1'b0; v_cmt = 1'b0;
            // Wait for valid_out
            for (int w = 0; w < 10; w++) begin
                @(posedge clk_1x_s);
                if (v_ovld) begin
                    for (int i = 0; i < 16; i++) begin
                        if (v_out[i] !== $signed(s6_dw_e[i])) begin
                            $display("[S6 DW FAIL] ln=%0d got=%0d exp=%0d", i, v_out[i], $signed(s6_dw_e[i]));
                            s6_err++;
                        end
                    end
                    break;
                end
            end
            // Also test GATE_MUL: a=40, b=-30 -> prod=-1200, M=2048, sh=15, rnd=16384 -> (-2457600+16384)>>>15 = -75
            @(negedge clk_1x_s);
            v_mode = 2'd0; v_vld = 1'b1; v_clr = 1'b1; v_cmt = 1'b0;
            for (int i = 0; i < 16; i++) begin
                v_ina[i] = 8'sd40; v_inb[i] = -8'sd30;
                v_ma[i] = 16'sd2048; v_sh[i] = 5'd15; v_c48[i] = 48'sd16384;
            end
            @(negedge clk_1x_s); v_vld = 1'b0; v_clr = 1'b0;
            repeat (3) @(negedge clk_1x_s);
            v_vld = 1'b1; v_cmt = 1'b1;
            @(negedge clk_1x_s); v_vld = 1'b0; v_cmt = 1'b0;
            for (int w = 0; w < 10; w++) begin
                @(posedge clk_1x_s);
                if (v_ovld) begin
                    for (int i = 0; i < 16; i++) if (v_out[i] !== -8'sd75) s6_err++;
                    break;
                end
            end
            $display("[SCENARIO 6: vec_post_unit Real LFM DW7x7 (48b C) + GATE_MUL] errors=%0d", s6_err);
            total_errs += s6_err;
            repeat (4) @(posedge clk_1x_s);
        end

        // ---------------------------------------------------------------------
        // SCENARIO 7: vec_post_unit DUAL_SCALE_RES_ADD (Linear & ReLU) + MaxPool3x3 + AvgPool2x2
        // ---------------------------------------------------------------------
        begin
            int s7_err = 0;
            // Dual-Scale ResAdd: a=50, M_a=12000 (600k), b=-80, M_b=10000 (-800k), sh=13, rnd=4096
            // sum = -200000 + 4096 = -195904 -> >>>13 = -24 (Linear=-24, ReLU=0)
            for (int relu_t = 0; relu_t < 2; relu_t++) begin
                @(negedge clk_1x_s);
                v_mode = 2'd2; v_sub = relu_t[0]; v_vld = 1'b1; v_clr = 1'b1; v_cmt = 1'b0;
                for (int i = 0; i < 16; i++) begin
                    v_ina[i] = 8'sd50; v_inb[i] = -8'sd80;
                    v_ma[i] = 16'sd12000; v_mb[i] = 16'sd10000; v_sh[i] = 5'd13; v_c48[i] = 48'sd4096;
                end
                @(negedge clk_1x_s);
                v_clr = 1'b0; v_cmt = 1'b1;
                @(negedge clk_1x_s);
                v_vld = 1'b0; v_cmt = 1'b0;
                for (int w = 0; w < 10; w++) begin
                    @(posedge clk_1x_s);
                    if (v_ovld) begin
                        logic signed [7:0] ev = relu_t ? 8'sd0 : -8'sd24;
                        for (int i = 0; i < 16; i++) if (v_out[i] !== ev) s7_err++;
                        break;
                    end
                end
                repeat (2) @(posedge clk_1x_s);
            end
            // 3x3 MaxPool (9 taps: -10..+70 -> max=70)
            for (int t = 0; t < 9; t++) begin
                @(negedge clk_1x_s);
                v_mode = 2'd3; v_sub = 1'b0; v_vld = 1'b1; v_clr = (t == 0); v_cmt = (t == 8);
                for (int i = 0; i < 16; i++) v_ina[i] = -8'sd10 + t * 8'sd10;
            end
            @(negedge clk_1x_s); v_vld = 1'b0; v_clr = 1'b0; v_cmt = 1'b0;
            for (int w = 0; w < 10; w++) begin
                @(posedge clk_1x_s);
                if (v_ovld) begin
                    for (int i = 0; i < 16; i++) if (v_out[i] !== 8'sd70) s7_err++;
                    break;
                end
            end
            repeat (2) @(posedge clk_1x_s);
            // 2x2 AvgPool (4 taps: 10, 20, 30, 41 -> sum=101, (101+2)>>>2 = 25)
            begin
                logic signed [7:0] av [4] = '{8'sd10, 8'sd20, 8'sd30, 8'sd41};
                for (int t = 0; t < 4; t++) begin
                    @(negedge clk_1x_s);
                    v_mode = 2'd3; v_sub = 1'b1; v_vld = 1'b1; v_clr = (t == 0); v_cmt = (t == 3);
                    for (int i = 0; i < 16; i++) v_ina[i] = av[t];
                end
                @(negedge clk_1x_s); v_vld = 1'b0; v_clr = 1'b0; v_cmt = 1'b0;
                for (int w = 0; w < 10; w++) begin
                    @(posedge clk_1x_s);
                    if (v_ovld) begin
                        for (int i = 0; i < 16; i++) if (v_out[i] !== 8'sd25) s7_err++;
                        break;
                    end
                end
            end
            $display("[SCENARIO 7: vec_post_unit DUAL_SCALE_RES_ADD + MaxPool3x3 + AvgPool2x2] errors=%0d", s7_err);
            total_errs += s7_err;
        end

        if (total_errs == 0)
            $display("\n================ ALL 7 V2.5 REAL-WEIGHT XSIM TESTS PASSED (0 ERRORS) ================");
        else
            $display("\n================ V2.5 XSIM FAILED: total_errs=%0d ================", total_errs);
        $finish;
    end

endmodule
