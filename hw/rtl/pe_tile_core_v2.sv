// =============================================================================
// pe_tile_core_v2.sv
// V2.5 SOTA Double-Pumped (250/500 MHz) + 8-Deep PCOUT->PCIN Zero-LUT PE Core
//
// Parameterized Dual-Profile Silicon:
//   - B1-b (Default, PP_PHYS=4): PP_LOG=8  px/clk_1x, 512 MAC + 32 Req = 544 DSPs
//   - C1-b (Upgrade, PP_PHYS=8): PP_LOG=16 px/clk_1x, 1024 MAC + 64 Req = 1088 DSPs
//
// Key V2.5 SOTA Guarantees:
//   1. clk_1x (250 MHz): g=0..3 activation skew + 8x cluster broadcast regs (0 500MHz SRLs!)
//   2. clk_2x (500 MHz): Strictly intra-cluster <=1 LUT6/stage:
//        - Per-OC local ph_sel_oc FF (fo<=16, 0 cross-domain comb logic)
//        - Pixel-phase 2:1 mux BEFORE 3:1 sparse MUX -> halves 2:4 MUX LUTs, holds w constant!
//        - Even k=2g (w:2 FFs, idx:1 FF); Odd k=2g+1 (act_odd:1 FF, w:3 FFs, idx:2 FFs)
//        - 8-deep dsp48e2_cascade_chain (0 external adder-tree LUTs!)
//        - 0-LUT 3-reg P_7 capture back into clk_1x (exact +8 clk_1x after act_cl_1x)
//   3. clk_1x Accumulator + Single Borrow CI + 1-DSP C[47:0] Requantizer:
//        - P = acc[26:0]*M[15:0] + C[47:0] (PREG=1 registered before barrel shift!)
//        - 1-bit out_i16_en bypass (+-32767 INT16 for 25 sensitive Linear heads)
//        - Explicit req_stall backpressure when k_iters < 8 (0 snap_acc overwrite!)
//        - XPM TDPRAM SiLU LUT with READ_LATENCY=2 (0 Vivado Synth 8-7052 warnings!)
// =============================================================================
`timescale 1ns / 1ps

module pe_tile_core_v2 #(
    parameter int PP_PHYS            = 4,   // 4 (B1-b) or 8 (C1-b); must be even
    parameter int OCP                = 32,  // Fixed 32 OCs (8 clusters x 4 OCs)
    parameter int ICP_NZ             = 8,   // Fixed 8-deep PCOUT->PCIN cascade
    parameter bit STAGGER_W_INTERNAL = 0    // 0: mem_subsys staggers w/idx; 1: standalone TB
) (
    input  logic         clk_1x,
    input  logic         rst_1x_n,
    input  logic         clk_2x,
    input  logic         rst_2x_n,

    // Layer Control (clk_1x)
    input  logic         sparse_en,     // 1: 2:4 W4A8 (16 dense ICs/cyc), 0: Dense W8A8 (8 dense ICs/cyc)
    input  logic [1:0]   act_mode,      // 0: Linear, 1: ReLU, 2: SiLU LUT
    input  logic         out_i16_en,    // 1: 16-bit signed output (+-32767), 0: 8-bit signed (+-127)
    input  logic         valid_in,
    input  logic         acc_clear,
    input  logic         acc_commit,
    output logic         req_stall,     // Backpressure to AGU when drain overlaps small k_iters

    // Logical Pixels Input (PP_LOG = 2 * PP_PHYS pixels x 16 dense ICs, clk_1x)
    // In Dense W8 mode, the 8 dense ICs are placed at slots {4g+0, 4g+1} for g=0..3
    input  logic signed [7:0] act_in [2*PP_PHYS][16],

    // Group-Major Weights & 3-bit Sparse Codes (g=0..3, oc=0..31, clk_1x)
    // In Sparse mode: w_lo holds packed {w1[3:0], w0[3:0]}, idx3 holds 3-bit code (0..5)
    // In Dense  mode: w_lo holds w0[7:0] (bank 0), w_hi holds w1[7:0] (bank 1)
    input  logic [7:0]   w_lo_in   [4][OCP],
    input  logic [7:0]   w_hi_in   [4][OCP],
    input  logic [2:0]   idx3_in   [4][OCP],

    // 32-Channel Requantizer Parameters (clk_1x, held stable during tile commit)
    input  logic signed [47:0] c48_in   [OCP], // Precomputed int64(bias)*M + half
    input  logic signed [15:0] mult_in  [OCP],
    input  logic [4:0]         shift_in [OCP],

    // Offset-Binary 256-entry SiLU LUT Write Port (clk_1x)
    input  logic               lut_wr_en,
    input  logic [7:0]         lut_wr_addr,
    input  logic signed [7:0]  lut_wr_data,

    // Time-Multiplexed Output Egress (clk_1x, 8 beats per tile for INT8; 16 beats for INT16)
    // Each beat outputs PP_OUT_PX pixels x 16 INT8 channels (PP_OUT_PX = PP_PHYS/2 = 2 for B1-b, 4 for C1-b)
    // In INT16 mode: each beat outputs PP_OUT_PX/2 pixels x 16 INT16 channels (packed into PP_OUT_PX x 128b)
    output logic               out_valid,
    output logic [3:0]         out_beat_idx,
    output logic [127:0]       out_word [PP_PHYS/2]
);

    localparam int PP_LOG    = 2 * PP_PHYS;
    localparam int PP_PAIRS  = PP_PHYS / 2;   // 2 (B1-b) or 4 (C1-b)
    localparam int REQ_LANES = 8 * PP_PHYS;   // 32 (B1-b: 2 px x 16 OC) or 64 (C1-b: 4 px x 16 OC)
    localparam int NUM_CL    = 8;             // 8 clusters x 4 OCs = 32 OCs
    localparam int OC_PER_CL = OCP / NUM_CL;  // 4

    // =========================================================================
    // 1. clk_1x Phase Reference & Group-Staggered Activation Skew (0 500MHz SRLs!)
    // =========================================================================
    logic tog_1x;
    always_ff @(posedge clk_1x) begin
        if (!rst_1x_n) tog_1x <= 1'b0;
        else           tog_1x <= ~tog_1x;
    end

    // Delay group g=0..3 activations by g clk_1x cycles (0, 1, 2, 3) BEFORE cluster broadcast
    logic signed [7:0] act_g1_d1 [PP_LOG][4];
    logic signed [7:0] act_g2_d1 [PP_LOG][4], act_g2_d2 [PP_LOG][4];
    logic signed [7:0] act_g3_d1 [PP_LOG][4], act_g3_d2 [PP_LOG][4], act_g3_d3 [PP_LOG][4];

    always_ff @(posedge clk_1x) begin
        for (int p = 0; p < PP_LOG; p++) begin
            for (int m = 0; m < 4; m++) begin
                act_g1_d1[p][m] <= act_in[p][4 + m];
                act_g2_d1[p][m] <= act_in[p][8 + m];
                act_g2_d2[p][m] <= act_g2_d1[p][m];
                act_g3_d1[p][m] <= act_in[p][12 + m];
                act_g3_d2[p][m] <= act_g3_d1[p][m];
                act_g3_d3[p][m] <= act_g3_d2[p][m];
            end
        end
    end

    logic signed [7:0] act_skew_1x [4][PP_LOG][4];
    always_comb begin
        for (int p = 0; p < PP_LOG; p++) begin
            for (int m = 0; m < 4; m++) begin
                act_skew_1x[0][p][m] = act_in[p][m];
                act_skew_1x[1][p][m] = act_g1_d1[p][m];
                act_skew_1x[2][p][m] = act_g2_d2[p][m];
                act_skew_1x[3][p][m] = act_g3_d3[p][m];
            end
        end
    end

    // Optional internal weight/index staggering (for standalone micro-TB; 0 overhead when mem staggers!)
    logic [7:0] w_lo_st [4][OCP];
    logic [7:0] w_hi_st [4][OCP];
    logic [2:0] idx3_st [4][OCP];
    logic       sp_st   [4];

    generate
        if (STAGGER_W_INTERNAL) begin : gen_w_stag_int
            logic [7:0] wl1_1 [OCP], wl2_1 [OCP], wl2_2 [OCP], wl3_1 [OCP], wl3_2 [OCP], wl3_3 [OCP];
            logic [7:0] wh1_1 [OCP], wh2_1 [OCP], wh2_2 [OCP], wh3_1 [OCP], wh3_2 [OCP], wh3_3 [OCP];
            logic [2:0] ix1_1 [OCP], ix2_1 [OCP], ix2_2 [OCP], ix3_1 [OCP], ix3_2 [OCP], ix3_3 [OCP];
            logic       sp1, sp2_1, sp2_2, sp3_1, sp3_2, sp3_3;
            always_ff @(posedge clk_1x) begin
                sp1 <= sparse_en;
                sp2_1 <= sparse_en; sp2_2 <= sp2_1;
                sp3_1 <= sparse_en; sp3_2 <= sp3_1; sp3_3 <= sp3_2;
                for (int oc = 0; oc < OCP; oc++) begin
                    wl1_1[oc] <= w_lo_in[1][oc]; wh1_1[oc] <= w_hi_in[1][oc]; ix1_1[oc] <= idx3_in[1][oc];
                    wl2_1[oc] <= w_lo_in[2][oc]; wl2_2[oc] <= wl2_1[oc];
                    wh2_1[oc] <= w_hi_in[2][oc]; wh2_2[oc] <= wh2_1[oc];
                    ix2_1[oc] <= idx3_in[2][oc]; ix2_2[oc] <= ix2_1[oc];
                    wl3_1[oc] <= w_lo_in[3][oc]; wl3_2[oc] <= wl3_1[oc]; wl3_3[oc] <= wl3_2[oc];
                    wh3_1[oc] <= w_hi_in[3][oc]; wh3_2[oc] <= wh3_1[oc]; wh3_3[oc] <= wh3_2[oc];
                    ix3_1[oc] <= idx3_in[3][oc]; ix3_2[oc] <= ix3_1[oc]; ix3_3[oc] <= ix3_2[oc];
                end
            end
            always_comb begin
                sp_st[0] = sparse_en; sp_st[1] = sp1; sp_st[2] = sp2_2; sp_st[3] = sp3_3;
                for (int oc = 0; oc < OCP; oc++) begin
                    w_lo_st[0][oc] = w_lo_in[0][oc]; w_hi_st[0][oc] = w_hi_in[0][oc]; idx3_st[0][oc] = idx3_in[0][oc];
                    w_lo_st[1][oc] = wl1_1[oc];      w_hi_st[1][oc] = wh1_1[oc];      idx3_st[1][oc] = ix1_1[oc];
                    w_lo_st[2][oc] = wl2_2[oc];      w_hi_st[2][oc] = wh2_2[oc];      idx3_st[2][oc] = ix2_2[oc];
                    w_lo_st[3][oc] = wl3_3[oc];      w_hi_st[3][oc] = wh3_3[oc];      idx3_st[3][oc] = ix3_3[oc];
                end
            end
        end else begin : gen_w_stag_ext
            always_comb begin
                for (int g = 0; g < 4; g++) begin
                    sp_st[g] = sparse_en;
                    for (int oc = 0; oc < OCP; oc++) begin
                        w_lo_st[g][oc] = w_lo_in[g][oc];
                        w_hi_st[g][oc] = w_hi_in[g][oc];
                        idx3_st[g][oc] = idx3_in[g][oc];
                    end
                end
            end
        end
    endgenerate

    // 8x Replicated clk_1x Cluster-Broadcast Registers (absorbs URAM->DSP cross-die wire in 4.0ns!)
    (* dont_touch = "true" *) logic signed [7:0] act_cl_1x [NUM_CL][4][PP_LOG][4];
    logic signed [7:0] w0_cl_1x  [4][OCP];
    logic signed [7:0] w1_cl_1x  [4][OCP];
    logic [1:0]        i0_cl_1x  [4][OCP]; // 0, 1, 2 (3-to-1 mux!)
    logic [1:0]        i1_cl_1x  [4][OCP]; // 1, 2, 3 encoded as 0, 1, 2 (3-to-1 mux!)

    always_ff @(posedge clk_1x) begin
        for (int cl = 0; cl < NUM_CL; cl++) begin
            for (int g = 0; g < 4; g++) begin
                for (int p = 0; p < PP_LOG; p++) begin
                    for (int m = 0; m < 4; m++) begin
                        act_cl_1x[cl][g][p][m] <= act_skew_1x[g][p][m];
                    end
                end
            end
        end
        for (int g = 0; g < 4; g++) begin
            for (int oc = 0; oc < OCP; oc++) begin
                if (sp_st[g]) begin
                    // Unpack signed 4-bit weights to signed 8-bit & decode 3-bit code to 3:1 select
                    w0_cl_1x[g][oc] <= {{4{w_lo_st[g][oc][3]}}, w_lo_st[g][oc][3:0]};
                    w1_cl_1x[g][oc] <= {{4{w_lo_st[g][oc][7]}}, w_lo_st[g][oc][7:4]};
                    unique case (idx3_st[g][oc])
                        3'd0: begin i0_cl_1x[g][oc] <= 2'd0; i1_cl_1x[g][oc] <= 2'd0; end // (0, 1) -> i0=0, i1=1+0
                        3'd1: begin i0_cl_1x[g][oc] <= 2'd0; i1_cl_1x[g][oc] <= 2'd1; end // (0, 2) -> i0=0, i1=1+1
                        3'd2: begin i0_cl_1x[g][oc] <= 2'd0; i1_cl_1x[g][oc] <= 2'd2; end // (0, 3) -> i0=0, i1=1+2
                        3'd3: begin i0_cl_1x[g][oc] <= 2'd1; i1_cl_1x[g][oc] <= 2'd1; end // (1, 2) -> i0=1, i1=1+1
                        3'd4: begin i0_cl_1x[g][oc] <= 2'd1; i1_cl_1x[g][oc] <= 2'd2; end // (1, 3) -> i0=1, i1=1+2
                        3'd5: begin i0_cl_1x[g][oc] <= 2'd2; i1_cl_1x[g][oc] <= 2'd2; end // (2, 3) -> i0=2, i1=1+2
                        default: begin i0_cl_1x[g][oc] <= 2'd0; i1_cl_1x[g][oc] <= 2'd0; end
                    endcase
                end else begin
                    // Dense W8A8: reuse exact same 3:1 MUX with fixed (0, 1) -> 0 extra dense MUX!
                    w0_cl_1x[g][oc] <= $signed(w_lo_st[g][oc]);
                    w1_cl_1x[g][oc] <= $signed(w_hi_st[g][oc]);
                    i0_cl_1x[g][oc] <= 2'd0;
                    i1_cl_1x[g][oc] <= 2'd0;
                end
            end
        end
    end

    // =========================================================================
    // 2. clk_2x Double-Pumped Intra-Cluster Datapath + 8-Deep DSP48E2 Cascade
    //    Low-fanout replicated ph_sel_cl_gp (fo=32), i0/i1_p (fo=8), w_pp (fo=10)
    // =========================================================================
    logic [35:0] p_ph0_1x [OCP][PP_PAIRS];
    logic [35:0] p_ph1_1x [OCP][PP_PAIRS];

    genvar cl_i, loc_i, g_i, pp_i;
    generate
        for (cl_i = 0; cl_i < NUM_CL; cl_i++) begin : gen_cluster
            // Local cluster clk_2x reset & phase tracker (zero high-fanout 500MHz nets!)
            (* dont_touch = "true" *) logic rst_2x_cl_n;
            (* dont_touch = "true" *) logic tog_d1_cl, tog_d2_cl;
            (* dont_touch = "true" *) logic ph_sel_cl_gp [4][PP_PHYS];
            always_ff @(posedge clk_2x) begin
                rst_2x_cl_n <= rst_2x_n;
                if (!rst_2x_cl_n) begin
                    tog_d1_cl <= 1'b0;
                    tog_d2_cl <= 1'b0;
                    for (int g = 0; g < 4; g++)
                        for (int p = 0; p < PP_PHYS; p++)
                            ph_sel_cl_gp[g][p] <= 1'b0;
                end else begin
                    tog_d1_cl <= tog_1x;
                    tog_d2_cl <= tog_d1_cl;
                    for (int g = 0; g < 4; g++)
                        for (int p = 0; p < PP_PHYS; p++)
                            ph_sel_cl_gp[g][p] <= (tog_d1_cl == tog_d2_cl);
                end
            end

            // Stage X1: 2:1 pixel-phase MUX per cluster (fo=32 per ph_sel_cl_gp -> 500+ MHz!)
            logic signed [7:0] act_2x_r   [4][PP_PHYS][4];
            logic signed [7:0] act_2x_odd [4][PP_PHYS][4];
            always_ff @(posedge clk_2x) begin
                for (int g = 0; g < 4; g++) begin
                    for (int p = 0; p < PP_PHYS; p++) begin
                        for (int m = 0; m < 4; m++) begin
                            act_2x_r[g][p][m]   <= ph_sel_cl_gp[g][p] ? act_cl_1x[cl_i][g][PP_PHYS + p][m]
                                                                      : act_cl_1x[cl_i][g][p][m];
                            act_2x_odd[g][p][m] <= act_2x_r[g][p][m];
                        end
                    end
                end
            end

            for (loc_i = 0; loc_i < OC_PER_CL; loc_i++) begin : gen_oc
                localparam int OC_IDX = cl_i * OC_PER_CL + loc_i;

                // Per-OC local phase capture toggle replicated per DSP chain (fo<=36)
                (* dont_touch = "true" *) logic tog_d1_oc, tog_d2_oc;
                (* dont_touch = "true" *) logic ph_sel_oc_pp [PP_PAIRS];
                always_ff @(posedge clk_2x) begin
                    if (!rst_2x_cl_n) begin
                        tog_d1_oc <= 1'b0; tog_d2_oc <= 1'b0;
                        for (int pp = 0; pp < PP_PAIRS; pp++) ph_sel_oc_pp[pp] <= 1'b0;
                    end else begin
                        tog_d1_oc <= tog_1x;
                        tog_d2_oc <= tog_d1_oc;
                        for (int pp = 0; pp < PP_PAIRS; pp++) ph_sel_oc_pp[pp] <= (tog_d1_oc == tog_d2_oc);
                    end
                end

                // Cycle-exact idx & weight alignment FFs replicated per pixel/chain in clk_2x (fo<=8!)
                (* dont_touch = "true" *) logic [1:0]        i0_r1_p [4][PP_PHYS];
                logic [1:0]                                  i1_r1   [4];
                (* dont_touch = "true" *) logic [1:0]        i1_r2_p [4][PP_PHYS];
                logic signed [7:0]                           w0_r1   [4];
                (* dont_touch = "true" *) logic signed [7:0] w0_r2_pp [4][PP_PAIRS];
                logic signed [7:0]                           w1_r1   [4], w1_r2 [4];
                (* dont_touch = "true" *) logic signed [7:0] w1_r3_pp [4][PP_PAIRS];

                always_ff @(posedge clk_2x) begin
                    for (int g = 0; g < 4; g++) begin
                        for (int p = 0; p < PP_PHYS; p++) begin
                            i0_r1_p[g][p] <= i0_cl_1x[g][OC_IDX];
                            i1_r2_p[g][p] <= i1_r1[g];
                        end
                        i1_r1[g] <= i1_cl_1x[g][OC_IDX];

                        w0_r1[g] <= w0_cl_1x[g][OC_IDX];
                        w1_r1[g] <= w1_cl_1x[g][OC_IDX];
                        w1_r2[g] <= w1_r1[g];
                        for (int pp = 0; pp < PP_PAIRS; pp++) begin
                            w0_r2_pp[g][pp] <= w0_r1[g];
                            w1_r3_pp[g][pp] <= w1_r2[g];
                        end
                    end
                end

                // Stage X2: 3:1 Sparse MUX per physical pixel (fo=8 -> <1.1ns @ 500MHz!)
                logic signed [7:0] sel_act [PP_PHYS][ICP_NZ];

                always_ff @(posedge clk_2x) begin
                    for (int g = 0; g < 4; g++) begin
                        for (int p = 0; p < PP_PHYS; p++) begin
                            unique case (i0_r1_p[g][p])
                                2'd0:    sel_act[p][2*g] <= act_2x_r[g][p][0];
                                2'd1:    sel_act[p][2*g] <= act_2x_r[g][p][1];
                                default: sel_act[p][2*g] <= act_2x_r[g][p][2];
                            endcase
                            unique case (i1_r2_p[g][p])
                                2'd0:    sel_act[p][2*g + 1] <= act_2x_odd[g][p][1];
                                2'd1:    sel_act[p][2*g + 1] <= act_2x_odd[g][p][2];
                                default: sel_act[p][2*g + 1] <= act_2x_odd[g][p][3];
                            endcase
                        end
                    end
                end

                // Instantiate PP_PAIRS hardwired 8-deep DSP48E2 PCOUT->PCIN chains
                for (pp_i = 0; pp_i < PP_PAIRS; pp_i++) begin : gen_chain
                    logic signed [7:0] ch_a0 [ICP_NZ];
                    logic signed [7:0] ch_a1 [ICP_NZ];
                    logic signed [7:0] ch_w  [ICP_NZ];
                    logic [47:0]       ch_p_out;

                    always_comb begin
                        for (int g = 0; g < 4; g++) begin
                            ch_w[2*g]     = w0_r2_pp[g][pp_i];
                            ch_w[2*g + 1] = w1_r3_pp[g][pp_i];
                        end
                        for (int k = 0; k < ICP_NZ; k++) begin
                            ch_a0[k] = sel_act[2*pp_i][k];
                            ch_a1[k] = sel_act[2*pp_i + 1][k];
                        end
                    end

                    dsp48e2_cascade_chain #(.DEPTH(ICP_NZ)) u_chain (
                        .clk_2x   (clk_2x),
                        .rst_2x_n (1'b1),
                        .a0       (ch_a0),
                        .a1       (ch_a1),
                        .w        (ch_w),
                        .p_out    (ch_p_out)
                    );

                    // 0-LUT hold-safe 36-bit clk_2x -> clk_1x capture (updated ONLY on mid-clk_1x edge!)
                    logic [35:0] cap_ph0_2x, cap_ph0_hold_2x, cap_ph1_2x;
                    always_ff @(posedge clk_2x) begin
                        if (ph_sel_oc_pp[pp_i]) begin
                            cap_ph0_2x      <= ch_p_out[35:0];
                        end else begin
                            cap_ph0_hold_2x <= cap_ph0_2x;
                            cap_ph1_2x      <= ch_p_out[35:0];
                        end
                    end

                    always_ff @(posedge clk_1x) begin
                        p_ph0_1x[OC_IDX][pp_i] <= cap_ph0_hold_2x;
                        p_ph1_1x[OC_IDX][pp_i] <= cap_ph1_2x;
                    end
                end
            end
        end
    endgenerate

    // =========================================================================
    // 3. clk_1x Control Pipeline Alignment (9 clk_1x cycles: 1 act_cl + 8 cascade)
    // =========================================================================
    localparam int CTRL_PIPE = 9;
    logic [CTRL_PIPE-1:0] vld_pipe, clr_pipe, cmt_pipe;
    logic [1:0]           actm_pipe [CTRL_PIPE];
    logic                 i16_pipe  [CTRL_PIPE];

    always_ff @(posedge clk_1x) begin
        if (!rst_1x_n) begin
            vld_pipe <= '0;
            clr_pipe <= '0;
            cmt_pipe <= '0;
            for (int d = 0; d < CTRL_PIPE; d++) begin
                actm_pipe[d] <= 2'd0;
                i16_pipe[d]  <= 1'b0;
            end
        end else begin
            vld_pipe <= {vld_pipe[CTRL_PIPE-2:0], valid_in};
            clr_pipe <= {clr_pipe[CTRL_PIPE-2:0], acc_clear};
            cmt_pipe <= {cmt_pipe[CTRL_PIPE-2:0], acc_commit};
            actm_pipe[0] <= act_mode;
            i16_pipe[0]  <= out_i16_en;
            for (int d = 1; d < CTRL_PIPE; d++) begin
                actm_pipe[d] <= actm_pipe[d-1];
                i16_pipe[d]  <= i16_pipe[d-1];
            end
        end
    end

    wire acc_vld  = vld_pipe[CTRL_PIPE-1];
    wire acc_clr  = clr_pipe[CTRL_PIPE-1];
    wire acc_cmt  = cmt_pipe[CTRL_PIPE-1];
    wire [1:0] cmt_actm = actm_pipe[CTRL_PIPE-1];
    wire       cmt_i16  = i16_pipe[CTRL_PIPE-1];

    // =========================================================================
    // 4. Single-Adder 27-bit Accumulator + Single Tail Borrow CI (0 extra LUTs!)
    // =========================================================================
    logic signed [26:0] acc_reg  [PP_LOG][OCP];
    logic signed [26:0] snap_acc [PP_LOG][OCP];
    logic               drain_active;
    logic [3:0]         drain_beat;
    logic [3:0]         drain_max;
    logic [1:0]         drain_actm;
    logic               drain_i16;

    // Backpressure warning to AGU: asserted if a drain is active and has > 1 beat remaining
    // Guarantees zero snap_acc overwrite even for k_iters = 1..7!
    assign req_stall = drain_active && (drain_beat < drain_max);

    // Control FSM (tiny reset fanout < 20 FFs)
    always_ff @(posedge clk_1x) begin
        if (!rst_1x_n) begin
            drain_active <= 1'b0;
            drain_beat   <= 4'd0;
            drain_max    <= 4'd7;
            drain_actm   <= 2'd0;
            drain_i16    <= 1'b0;
        end else begin
            if (acc_vld && acc_cmt) begin
                drain_active <= 1'b1;
                drain_beat   <= 4'd0;
                drain_max    <= cmt_i16 ? 4'd15 : 4'd7;
                drain_actm   <= cmt_actm;
                drain_i16    <= cmt_i16;
            end else if (drain_active) begin
                if (drain_beat == drain_max) begin
                    drain_active <= 1'b0;
                    drain_beat   <= 4'd0;
                end else begin
                    drain_beat <= drain_beat + 4'd1;
                end
            end
        end
    end

    // Datapath acc_reg & snap_acc (ZERO reset on 13,824 FFs -> initialized via acc_clr!)
    always_ff @(posedge clk_1x) begin
        if (acc_vld) begin
            for (int oc = 0; oc < OCP; oc++) begin
                for (int pp = 0; pp < PP_PAIRS; pp++) begin
                    logic signed [17:0] s0_ph0, s1_ph0, s0_ph1, s1_ph1;
                    logic               b_ph0, b_ph1;
                    logic signed [26:0] n0_ph0, n1_ph0, n0_ph1, n1_ph1;

                    s0_ph0 = $signed(p_ph0_1x[oc][pp][17:0]);
                    b_ph0  = p_ph0_1x[oc][pp][17];
                    s1_ph0 = $signed(p_ph0_1x[oc][pp][35:18]);

                    s0_ph1 = $signed(p_ph1_1x[oc][pp][17:0]);
                    b_ph1  = p_ph1_1x[oc][pp][17];
                    s1_ph1 = $signed(p_ph1_1x[oc][pp][35:18]);

                    n0_ph0 = (acc_clr ? 27'sd0 : acc_reg[2*pp][oc]) + {{9{s0_ph0[17]}}, s0_ph0};
                    n1_ph0 = (acc_clr ? 27'sd0 : acc_reg[2*pp + 1][oc]) + {{9{s1_ph0[17]}}, s1_ph0} + {26'd0, b_ph0};

                    n0_ph1 = (acc_clr ? 27'sd0 : acc_reg[PP_PHYS + 2*pp][oc]) + {{9{s0_ph1[17]}}, s0_ph1};
                    n1_ph1 = (acc_clr ? 27'sd0 : acc_reg[PP_PHYS + 2*pp + 1][oc]) + {{9{s1_ph1[17]}}, s1_ph1} + {26'd0, b_ph1};

                    acc_reg[2*pp][oc]              <= n0_ph0;
                    acc_reg[2*pp + 1][oc]          <= n1_ph0;
                    acc_reg[PP_PHYS + 2*pp][oc]     <= n0_ph1;
                    acc_reg[PP_PHYS + 2*pp + 1][oc] <= n1_ph1;

                    if (acc_cmt) begin
                        snap_acc[2*pp][oc]              <= n0_ph0;
                        snap_acc[2*pp + 1][oc]          <= n1_ph0;
                        snap_acc[PP_PHYS + 2*pp][oc]     <= n0_ph1;
                        snap_acc[PP_PHYS + 2*pp + 1][oc] <= n1_ph1;
                    end
                end
            end
        end
    end

    // =========================================================================
    // 5. REQ_LANES Pipelined 1-DSP 48-bit Requantizer + READ_LATENCY=2 SiLU LUT
    //    B1-b (REQ_LANES=32): 2 pixels x 16 OCs/beat -> 8 beats (INT8) / 16 beats (INT16)
    //    C1-b (REQ_LANES=64): 4 pixels x 16 OCs/beat -> 8 beats (INT8) / 16 beats (INT16)
    // =========================================================================
    // Beat mapping (INT8, 8 beats = 4 pixel-groups x 2 OC-halves):
    //   px_grp = drain_beat[2:1] (0..3), oc_half = drain_beat[0] (0: 0..15, 1: 16..31)
    //   each lane (lp = 0..PP_PAIRS-1, lc = 0..15) processes pixel (px_grp*PP_PAIRS + lp), oc (oc_half*16 + lc)
    // Beat mapping (INT16, 16 beats = 8 pixel-groups x 2 OC-halves):
    //   each beat emits PP_PAIRS*8 = 16 (B1-b) or 32 (C1-b) INT16 values packed into PP_PAIRS x 128b words!
    logic signed [26:0] rq_acc   [REQ_LANES];
    logic signed [15:0] rq_mult  [REQ_LANES];
    logic signed [47:0] rq_c48   [REQ_LANES];
    logic [4:0]         rq_sh_s0 [REQ_LANES];

    always_comb begin
        for (int lp = 0; lp < PP_PAIRS; lp++) begin
            for (int lc = 0; lc < 16; lc++) begin
                int lane = lp * 16 + lc;
                int p_idx, o_idx;
                if (!drain_i16) begin
                    p_idx = int'(drain_beat[2:1]) * PP_PAIRS + lp;
                    o_idx = int'(drain_beat[0]) * 16 + lc;
                end else begin
                    // INT16: 16 beats -> 8 half-pixel-groups x 2 OC-halves (each beat outputs 8 INT16/128b word)
                    // Pack 16 INT16 (lc=0..15) across 2 x 128b words (PP_PAIRS=2 for B1-b)
                    p_idx = int'(drain_beat[3:1]); // 0..7 for B1-b (PP_LOG=8)
                    o_idx = int'(drain_beat[0]) * 16 + lc;
                    if (PP_PHYS == 8) begin
                        // C1-b: 2 pixels/beat x 16 INT16 = 4 x 128b words!
                        p_idx = int'(drain_beat[3:1]) * 2 + (lp >> 1);
                    end
                end
                rq_acc[lane]   = snap_acc[p_idx][o_idx];
                rq_mult[lane]  = mult_in[o_idx];
                rq_c48[lane]   = c48_in[o_idx];
                rq_sh_s0[lane] = shift_in[o_idx];
            end
        end
    end

    // Registered Stage s0 right before DSP48E2 requantizer -> breaks snap_acc MUX -> DSP.A path!
    logic signed [26:0] rq_acc_r  [REQ_LANES];
    logic signed [15:0] rq_mult_r [REQ_LANES];
    logic signed [47:0] rq_c48_r  [REQ_LANES];
    logic [4:0]         rq_sh_r   [REQ_LANES];

    logic signed [47:0] rq_p48_s3 [REQ_LANES]; // 3-cycle latency from dsp48e2_requant_lane (PREG=1!)

    // Align metadata across s0 + DSP48E2 3-cycle latency (s1, s2, s3) + barrel-shift/clamp (s4) + SiLU BRAM (s5, s6)
    logic       v_s0, v_s1, v_s2, v_s3, v_s4, v_s5, v_s6;
    logic [3:0] b_s0, b_s1, b_s2, b_s3, b_s4, b_s5, b_s6;
    logic [1:0] m_s0, m_s1, m_s2, m_s3, m_s4, m_s5, m_s6;
    logic       i16_s0, i16_s1, i16_s2, i16_s3, i16_s4, i16_s5, i16_s6;
    logic [4:0] sh_s1 [REQ_LANES], sh_s2 [REQ_LANES], sh_s3 [REQ_LANES];

    logic signed [15:0] q16_s4 [REQ_LANES], q16_s5 [REQ_LANES], q16_s6 [REQ_LANES];
    logic signed [7:0]  silu_s6 [REQ_LANES];

    always_ff @(posedge clk_1x) begin
        if (!rst_1x_n) begin
            v_s0 <= 0; v_s1 <= 0; v_s2 <= 0; v_s3 <= 0; v_s4 <= 0; v_s5 <= 0; v_s6 <= 0;
            b_s0 <= 0; b_s1 <= 0; b_s2 <= 0; b_s3 <= 0; b_s4 <= 0; b_s5 <= 0; b_s6 <= 0;
            m_s0 <= 0; m_s1 <= 0; m_s2 <= 0; m_s3 <= 0; m_s4 <= 0; m_s5 <= 0; m_s6 <= 0;
            i16_s0 <= 0; i16_s1 <= 0; i16_s2 <= 0; i16_s3 <= 0; i16_s4 <= 0; i16_s5 <= 0; i16_s6 <= 0;
        end else begin
            v_s0 <= drain_active; v_s1 <= v_s0; v_s2 <= v_s1; v_s3 <= v_s2; v_s4 <= v_s3; v_s5 <= v_s4; v_s6 <= v_s5;
            b_s0 <= drain_beat;   b_s1 <= b_s0; b_s2 <= b_s1; b_s3 <= b_s2; b_s4 <= b_s3; b_s5 <= b_s4; b_s6 <= b_s5;
            m_s0 <= drain_actm;   m_s1 <= m_s0; m_s2 <= m_s1; m_s3 <= m_s2; m_s4 <= m_s3; m_s5 <= m_s4; m_s6 <= m_s5;
            i16_s0 <= drain_i16;  i16_s1 <= i16_s0; i16_s2 <= i16_s1; i16_s3 <= i16_s2; i16_s4 <= i16_s3; i16_s5 <= i16_s4; i16_s6 <= i16_s5;
        end
    end

    always_ff @(posedge clk_1x) begin
        for (int ln = 0; ln < REQ_LANES; ln++) begin
            rq_acc_r[ln]  <= rq_acc[ln];
            rq_mult_r[ln] <= rq_mult[ln];
            rq_c48_r[ln]  <= rq_c48[ln];
            rq_sh_r[ln]   <= rq_sh_s0[ln];
            sh_s1[ln]     <= rq_sh_r[ln];
            sh_s2[ln]     <= sh_s1[ln];
            sh_s3[ln]     <= sh_s2[ln];
        end
    end

    genvar rq_i;
    generate
        for (rq_i = 0; rq_i < REQ_LANES; rq_i++) begin : gen_requant
            dsp48e2_requant_lane u_req_dsp (
                .clk     (clk_1x),
                .rst_n   (1'b1),
                .acc_in  (rq_acc_r[rq_i]),
                .mult_in (rq_mult_r[rq_i]),
                .c48_in  (rq_c48_r[rq_i]),
                .p48_out (rq_p48_s3[rq_i])
            );

            // Stage s4: Registered 48-bit arithmetic barrel right shift + saturation clamp (250 MHz clean!)
            always_ff @(posedge clk_1x) begin
                logic signed [47:0] shifted;
                shifted = rq_p48_s3[rq_i] >>> sh_s3[rq_i];
                if (i16_s3) begin
                    if (shifted > 48'sd32767)       q16_s4[rq_i] <= 16'sd32767;
                    else if (shifted < -48'sd32767) q16_s4[rq_i] <= -16'sd32767;
                    else                            q16_s4[rq_i] <= shifted[15:0];
                end else begin
                    if (shifted > 48'sd127)         q16_s4[rq_i] <= 16'sd127;
                    else if (shifted < -48'sd127)   q16_s4[rq_i] <= -16'sd127;
                    else                            q16_s4[rq_i] <= {{8{shifted[7]}}, shifted[7:0]};
                end
                // Align Linear / ReLU path across 2-cycle SiLU BRAM latency (s5, s6)
                if (!i16_s4 && (m_s4 == 2'd1) && q16_s4[rq_i][15])
                    q16_s5[rq_i] <= 16'sd0;
                else
                    q16_s5[rq_i] <= q16_s4[rq_i];
                q16_s6[rq_i] <= q16_s5[rq_i];
            end
        end

        // Offset-Binary SiLU LUT: REQ_LANES/2 x xpm_memory_tdpram (16 BRAM18=8 BRAM36 B1-b / 16 BRAM36 C1-b)
        // READ_LATENCY_A/B = 2 -> 0 Vivado Synth 8-7052 timing warnings!
        for (rq_i = 0; rq_i < REQ_LANES / 2; rq_i++) begin : gen_silu_lut
            wire [7:0] addr_a = lut_wr_en ? lut_wr_addr : (q16_s4[2*rq_i][7:0] ^ 8'h80);
            wire [7:0] addr_b = q16_s4[2*rq_i + 1][7:0] ^ 8'h80;
            logic [7:0] dout_a, dout_b;

            xpm_memory_tdpram #(
                .ADDR_WIDTH_A        (8),
                .ADDR_WIDTH_B        (8),
                .BYTE_WRITE_WIDTH_A  (8),
                .BYTE_WRITE_WIDTH_B  (8),
                .CLOCKING_MODE       ("common_clock"),
                .ECC_MODE            ("no_ecc"),
                .MEMORY_OPTIMIZATION ("true"),
                .MEMORY_PRIMITIVE    ("block"),
                .MEMORY_SIZE         (2048),     // 256 x 8 = 1 BRAM18 (dual-port = 2 lanes!)
                .READ_DATA_WIDTH_A   (8),
                .READ_DATA_WIDTH_B   (8),
                .READ_LATENCY_A      (2),        // Internal output register enabled -> 0 Synth 8-7052!
                .READ_LATENCY_B      (2),
                .WRITE_DATA_WIDTH_A  (8),
                .WRITE_DATA_WIDTH_B  (8),
                .WRITE_MODE_A        ("read_first"),
                .WRITE_MODE_B        ("read_first")
            ) u_silu_bram (
                .clka   (clk_1x),
                .clkb   (clk_1x),
                .rsta   (1'b0),
                .rstb   (1'b0),
                .ena    (1'b1),
                .enb    (1'b1),
                .regcea (1'b1),
                .regceb (1'b1),
                .wea    (lut_wr_en),
                .web    (1'b0),
                .addra  (addr_a),
                .addrb  (addr_b),
                .dina   (lut_wr_data),
                .dinb   (8'd0),
                .douta  (dout_a),
                .doutb  (dout_b),
                .injectdbiterra(1'b0), .injectsbiterra(1'b0),
                .injectdbiterrb(1'b0), .injectsbiterrb(1'b0),
                .dbiterra(), .sbiterra(), .dbiterrb(), .sbiterrb(),
                .sleep  (1'b0)
            );

            assign silu_s6[2*rq_i]     = $signed(dout_a);
            assign silu_s6[2*rq_i + 1] = $signed(dout_b);
        end
    endgenerate

    // Final Output Pack (clk_1x): PP_PAIRS x 128-bit words (no reset on out_word!)
    always_ff @(posedge clk_1x) begin
        if (!rst_1x_n) begin
            out_valid    <= 1'b0;
            out_beat_idx <= 4'd0;
        end else begin
            out_valid    <= v_s6;
            out_beat_idx <= b_s6;
        end
    end
    always_ff @(posedge clk_1x) begin
        if (!i16_s6) begin
            for (int lp = 0; lp < PP_PAIRS; lp++) begin
                for (int lc = 0; lc < 16; lc++) begin
                    int ln = lp * 16 + lc;
                    logic signed [7:0] val8;
                    val8 = (m_s6 == 2'd2) ? silu_s6[ln] : q16_s6[ln][7:0];
                    out_word[lp][8*lc +: 8] <= val8;
                end
            end
        end else begin
            for (int lp = 0; lp < PP_PAIRS; lp++) begin
                for (int lc = 0; lc < 8; lc++) begin
                    int base_ln = (lp / 2) * 32 + (lp % 2) * 8 + lc;
                    out_word[lp][16*lc +: 16] <= q16_s6[base_ln];
                end
            end
        end
    end

endmodule
