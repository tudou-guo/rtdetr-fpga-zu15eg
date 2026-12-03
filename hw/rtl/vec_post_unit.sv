// =============================================================================
// vec_post_unit.sv
// V3.0 ("RTD6") Zero-Added-DSP High-Throughput Vector Post-Processing Engine
//
// Strict Resource Budget (100% clk_1x 250 MHz, 0 URAM, EXACT 16 DSP48E2):
//   1. 8-Pair Vertical PCOUT->PCIN Cascade (EXACT 16 DSP48E2, C48=0 Unbiased):
//        - COP_VEC_RES_DUAL: 8 ch/cyc (128b URAM bandwidth bound!)
//            DSP_A[k]: P_A = (a_i8 <<< 7) * M_a  (AREG=1, BREG=1, MREG=1, PREG=1)
//            DSP_B[k]: P_B = PCIN + b_ext * M_b  (AREG=2, BREG=2, MREG=1, PREG=1)
//            where b_ext = sub_op ? b_i16 : (b_i8 <<< 7)
//            Stage 4a (FF): parallel unbiased dual shift:
//              sh16 = (P_B + half_i16) >>> sh
//              sh8  = (P_B + half_i8)  >>> (sh + 7)
//            Stage 4b (FF): saturate + optional ReLU -> out_i16[8] & out_i8[8]
//        - COP_VEC_AVG_I16: 4-px parallel 2x2 Q8.7 INT16 accumulator (0 DSP)
//            Accumulates 4 spatial taps (sum18[4][8]) over 4 cycles, snapshots
//            and feeds 1 pixel (8 ch) EVERY cycle into DSP_A[0..7] * M_avg
//            (DSP_B=0 -> P_B = sum18 * M_avg) -> Stage 4a/4b -> out_i8[8]!
//   2. u_vec_lut16 (16 x RAMB18E2 = 8 BRAM36, READ_LATENCY=2, 0 DSP):
//        - COP_VEC_LUT16: 16 ch/cyc Q8.7 dual-table LUT ResAdd + optional ReLU
//            LUT_A[a^0x80] + LUT_B[b^0x80] -> FF(17b sum) -> FF((sum+64)>>>7 + clamp/ReLU)
//   3. 8-Pixel Parallel MaxPool3x3_s2 (0 DSP):
//        - Consumes 8 pixels x 16ch/cyc from existing PE URAM crossbar,
//          snapshots on commit, drains 2 pixels/cyc over 4 cycles (0 extra ports!)
// =============================================================================
`timescale 1ns / 1ps

module vec_post_unit #(
    parameter int LANES = 16
) (
    input  logic               clk,
    input  logic               rst_n,

    // -------------------------------------------------------------------------
    // A. LUT16 BRAM Write Ports (loaded by FSM-W: WTGT_VEC_LUT16_A / B)
    // -------------------------------------------------------------------------
    input  logic               lut_a_wr_en,
    input  logic [7:0]         lut_a_wr_addr,
    input  logic signed [15:0] lut_a_wr_data,
    input  logic               lut_b_wr_en,
    input  logic [7:0]         lut_b_wr_addr,
    input  logic signed [15:0] lut_b_wr_data,

    // -------------------------------------------------------------------------
    // B. COP_VEC_RES_DUAL (8 ch/cyc -> 16-DSP PCOUT->PCIN dual-tap)
    // -------------------------------------------------------------------------
    input  logic               res_vld_in,
    input  logic               res_sub_op,     // 0: i8+i8 (blk0), 1: i8+i16 (blk1)
    input  logic               res_relu_en,
    input  logic signed [7:0]  res_a_i8   [8],
    input  logic signed [7:0]  res_b_i8   [8],
    input  logic signed [15:0] res_b_i16  [8],
    input  logic signed [15:0] res_mult_a,
    input  logic signed [15:0] res_mult_b,
    input  logic [4:0]         res_shift,

    // -------------------------------------------------------------------------
    // C. COP_VEC_AVG_I16 (4-px parallel 2x2 Q8.7 INT16 -> feeds same 16 DSPs)
    // -------------------------------------------------------------------------
    input  logic               avg_vld_in,
    input  logic               avg_clr,
    input  logic               avg_cmt,
    input  logic               avg_relu_en,
    input  logic signed [15:0] avg_in     [4][8],
    input  logic signed [15:0] avg_mult,
    input  logic [4:0]         avg_shift,

    // Shared DSP Dual-Tap Output (for RES_DUAL & AVG_I16)
    output logic               dsp_out_valid,
    output logic               dsp_out_is_avg,
    output logic [1:0]         dsp_out_avg_px, // 0..3 pixel index within 4-px AvgPool tile
    output logic signed [15:0] dsp_out_i16 [8],
    output logic signed [7:0]  dsp_out_i8  [8],

    // -------------------------------------------------------------------------
    // D. COP_VEC_LUT16 (16 ch/cyc -> 8-BRAM36 Q8.7 LUT16_A + LUT16_B)
    // -------------------------------------------------------------------------
    input  logic               lut16_vld_in,
    input  logic               lut16_relu_en,
    input  logic signed [7:0]  lut16_in_a [16],
    input  logic signed [7:0]  lut16_in_b [16],
    output logic               lut16_vld_out,
    output logic signed [7:0]  lut16_out  [16],

    // -------------------------------------------------------------------------
    // E. COP_VEC_MAXPOOL (8-px parallel 3x3 s2 -> 2 px/cyc x 4 beats drain)
    // -------------------------------------------------------------------------
    input  logic               mp_vld_in,
    input  logic               mp_clr,
    input  logic               mp_cmt,
    input  logic signed [7:0]  mp_in       [8][16],
    output logic               mp_out_valid,
    output logic [1:0]         mp_out_pair_idx,
    output logic [127:0]       mp_out_word [2]
);

    // =========================================================================
    // 1. 4-Pixel Parallel AvgPool2x2 Q8.7 INT16 Accumulator (0 DSP!)
    //    4 taps accumulate into avg_acc[4][8] (18b signed) -> snapshot on avg_cmt
    //    -> streams 1 pixel (8 ch) / cycle for 4 cycles into DSP_A[0..7]!
    // =========================================================================
    logic signed [17:0] avg_acc  [4][8];
    logic signed [17:0] avg_snap [4][8];
    logic               avg_drain_active;
    logic [1:0]         avg_drain_cnt;
    logic               avg_snap_relu;
    logic signed [15:0] avg_snap_mult;
    logic [4:0]         avg_snap_sh;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            avg_drain_active <= 1'b0;
            avg_drain_cnt    <= 2'd0;
            avg_snap_relu    <= 1'b0;
            avg_snap_mult    <= 16'sd0;
            avg_snap_sh      <= 5'd0;
        end else begin
            if (avg_vld_in && avg_cmt) begin
                avg_drain_active <= 1'b1;
                avg_drain_cnt    <= 2'd0;
                avg_snap_relu    <= avg_relu_en;
                avg_snap_mult    <= avg_mult;
                avg_snap_sh      <= avg_shift;
            end else if (avg_drain_active) begin
                if (avg_drain_cnt == 2'd3) begin
                    avg_drain_active <= 1'b0;
                    avg_drain_cnt    <= 2'd0;
                end else begin
                    avg_drain_cnt <= avg_drain_cnt + 2'd1;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (avg_vld_in) begin
            for (int p = 0; p < 4; p++) begin
                for (int k = 0; k < 8; k++) begin
                    logic signed [17:0] nxt_s;
                    nxt_s = (avg_clr ? 18'sd0 : avg_acc[p][k]) + {{2{avg_in[p][k][15]}}, avg_in[p][k]};
                    avg_acc[p][k] <= nxt_s;
                    if (avg_cmt) begin
                        avg_snap[p][k] <= nxt_s;
                    end
                end
            end
        end
    end

    // =========================================================================
    // 2. Shared 8-Pair Vertical PCOUT->PCIN DSP48E2 Engine (EXACT 16 DSP48E2!)
    //    RES_DUAL and AVG_I16 are mutually exclusive ops in FSM-C.
    //    Latency: input -> DSP_A/B (4 cyc) -> Stage 4a shift (1 cyc) -> Stage 4b clamp (1 cyc) = 6 cyc
    // =========================================================================
    wire                dsp_in_vld   = avg_drain_active || res_vld_in;
    wire                dsp_in_isavg = avg_drain_active;
    wire [1:0]          dsp_in_avgpx = avg_drain_cnt;
    wire                dsp_in_relu  = avg_drain_active ? avg_snap_relu : res_relu_en;
    wire [4:0]          dsp_in_sh    = avg_drain_active ? avg_snap_sh   : res_shift;
    wire signed [15:0]  dsp_in_ma    = avg_drain_active ? avg_snap_mult : res_mult_a;
    wire signed [15:0]  dsp_in_mb    = avg_drain_active ? 16'sd0        : res_mult_b;

    logic signed [17:0] dsp_a_dat [8];
    logic signed [15:0] dsp_b_dat [8];
    always_comb begin
        for (int k = 0; k < 8; k++) begin
            if (avg_drain_active) begin
                dsp_a_dat[k] = avg_snap[avg_drain_cnt][k];
                dsp_b_dat[k] = 16'sd0;
            end else begin
                // Mandatory <<7 alignment of INT8 into Q8.7 for full 14-bit M_a/M_b precision!
                dsp_a_dat[k] = {{3{res_a_i8[k][7]}}, res_a_i8[k], 7'd0};
                dsp_b_dat[k] = res_sub_op ? res_b_i16[k] : {res_b_i8[k][7], res_b_i8[k], 7'd0};
            end
        end
    end

    // 4-cycle DSP cascade pipeline metadata (d1..d4) + Stage 4a (d5)
    logic       v_d1, v_d2, v_d3, v_d4, v_d5;
    logic       avg_d1, avg_d2, avg_d3, avg_d4, avg_d5;
    logic [1:0] px_d1, px_d2, px_d3, px_d4, px_d5;
    logic       relu_d1, relu_d2, relu_d3, relu_d4, relu_d5;
    logic [4:0]         sh_d1, sh_d2, sh_d3, sh_d4;
    logic [5:0]         sh_p7_d4;
    logic signed [47:0] half_i16_d4, half_i8_d4;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            v_d1 <= 1'b0; v_d2 <= 1'b0; v_d3 <= 1'b0; v_d4 <= 1'b0; v_d5 <= 1'b0;
            avg_d1 <= 1'b0; avg_d2 <= 1'b0; avg_d3 <= 1'b0; avg_d4 <= 1'b0; avg_d5 <= 1'b0;
            px_d1 <= 2'd0; px_d2 <= 2'd0; px_d3 <= 2'd0; px_d4 <= 2'd0; px_d5 <= 2'd0;
            relu_d1 <= 1'b0; relu_d2 <= 1'b0; relu_d3 <= 1'b0; relu_d4 <= 1'b0; relu_d5 <= 1'b0;
            sh_d1 <= 5'd0; sh_d2 <= 5'd0; sh_d3 <= 5'd0; sh_d4 <= 5'd0;
            sh_p7_d4 <= 6'd7; half_i16_d4 <= 48'sd0; half_i8_d4 <= 48'sd64;
            dsp_out_valid  <= 1'b0;
            dsp_out_is_avg <= 1'b0;
            dsp_out_avg_px <= 2'd0;
        end else begin
            v_d1    <= dsp_in_vld;   v_d2    <= v_d1;    v_d3    <= v_d2;    v_d4    <= v_d3;    v_d5    <= v_d4;
            avg_d1  <= dsp_in_isavg; avg_d2  <= avg_d1;  avg_d3  <= avg_d2;  avg_d4  <= avg_d3;  avg_d5  <= avg_d4;
            px_d1   <= dsp_in_avgpx; px_d2   <= px_d1;   px_d3   <= px_d2;   px_d4   <= px_d3;   px_d5   <= px_d4;
            relu_d1 <= dsp_in_relu;  relu_d2 <= relu_d1; relu_d3 <= relu_d2; relu_d4 <= relu_d3; relu_d5 <= relu_d4;
            sh_d1   <= dsp_in_sh;    sh_d2   <= sh_d1;   sh_d3   <= sh_d2;   sh_d4   <= sh_d3;

            // Pre-decode 48b rounding constants & sh+7 one cycle early from sh_d3 (0 latency delta, 250 MHz clean!)
            sh_p7_d4    <= {1'b0, sh_d3} + 6'd7;
            half_i16_d4 <= (sh_d3 > 5'd0) ? (48'sd1 <<< (sh_d3 - 5'd1)) : 48'sd0;
            half_i8_d4  <= (48'sd1 <<< ({1'b0, sh_d3} + 6'd6));

            dsp_out_valid  <= v_d5;
            dsp_out_is_avg <= avg_d5;
            dsp_out_avg_px <= px_d5;
        end
    end

    logic signed [47:0] dsp_b_p [8];

    genvar dk;
    generate
        for (dk = 0; dk < 8; dk++) begin : gen_vec_dsp_pair
            logic [47:0] p_casc_ab;
            logic [47:0] p_b_raw;

            // DSP_A: AREG=1, BREG=1, MREG=1, PREG=1 -> P_A = dsp_a_dat * dsp_in_ma (C48=0, 3 cycles)
            DSP48E2 #(
                .A_INPUT        ("DIRECT"),
                .B_INPUT        ("DIRECT"),
                .AMULTSEL       ("A"),
                .BMULTSEL       ("B"),
                .USE_MULT       ("MULTIPLY"),
                .USE_SIMD       ("ONE48"),
                .AREG           (1),
                .BREG           (1),
                .CREG           (0),
                .DREG           (0),
                .ADREG          (0),
                .MREG           (1),
                .PREG           (1),
                .INMODEREG      (0),
                .OPMODEREG      (0),
                .ALUMODEREG     (0),
                .CARRYINREG     (0),
                .CARRYINSELREG  (0)
            ) u_dsp_a (
                .CLK            (clk),
                .A              ({{12{dsp_a_dat[dk][17]}}, dsp_a_dat[dk]}),
                .B              ({{2{dsp_in_ma[15]}}, dsp_in_ma}),
                .C              (48'd0),
                .D              (27'd0),
                .ACIN           (30'd0), .BCIN(18'd0), .PCIN(48'd0),
                .CARRYCASCIN    (1'b0),  .MULTSIGNIN(1'b0),
                .CARRYIN        (1'b0),  .CARRYINSEL(3'b000),
                .INMODE         (5'b00000),
                .OPMODE         (9'b00_000_01_01), // Z=0, X+Y=M
                .ALUMODE        (4'b0000),
                .CEA1           (1'b0), .CEA2(1'b1),
                .CEB1           (1'b0), .CEB2(1'b1),
                .CEC            (1'b0), .CED(1'b0), .CEAD(1'b0),
                .CEM            (1'b1), .CEP(1'b1),
                .CEINMODE       (1'b0), .CECTRL(1'b0), .CEALUMODE(1'b0), .CECARRYIN(1'b0),
                .RSTA           (1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0),
                .RSTM           (1'b0), .RSTP(1'b0),
                .RSTINMODE      (1'b0), .RSTCTRL(1'b0), .RSTALUMODE(1'b0), .RSTALLCARRYIN(1'b0),
                .P              (),
                .PCOUT          (p_casc_ab),
                .ACOUT(), .BCOUT(), .CARRYOUT(), .CARRYCASCOUT(),
                .MULTSIGNOUT(), .OVERFLOW(), .UNDERFLOW(), .PATTERNBDETECT(), .PATTERNDETECT(), .XOROUT()
            );

            // DSP_B: AREG=2, BREG=2, MREG=1, PREG=1 -> P_B = PCIN + dsp_b_dat * dsp_in_mb (4 cycles exact!)
            DSP48E2 #(
                .A_INPUT        ("DIRECT"),
                .B_INPUT        ("DIRECT"),
                .AMULTSEL       ("A"),
                .BMULTSEL       ("B"),
                .USE_MULT       ("MULTIPLY"),
                .USE_SIMD       ("ONE48"),
                .AREG           (2),
                .BREG           (2),
                .CREG           (0),
                .DREG           (0),
                .ADREG          (0),
                .MREG           (1),
                .PREG           (1),
                .INMODEREG      (0),
                .OPMODEREG      (0),
                .ALUMODEREG     (0),
                .CARRYINREG     (0),
                .CARRYINSELREG  (0)
            ) u_dsp_b (
                .CLK            (clk),
                .A              ({{14{dsp_b_dat[dk][15]}}, dsp_b_dat[dk]}),
                .B              ({{2{dsp_in_mb[15]}}, dsp_in_mb}),
                .C              (48'd0),
                .D              (27'd0),
                .ACIN           (30'd0), .BCIN(18'd0), .PCIN(p_casc_ab),
                .CARRYCASCIN    (1'b0),  .MULTSIGNIN(1'b0),
                .CARRYIN        (1'b0),  .CARRYINSEL(3'b000),
                .INMODE         (5'b00000),
                .OPMODE         (9'b00_001_01_01), // Z=PCIN, X+Y=M
                .ALUMODE        (4'b0000),
                .CEA1           (1'b1), .CEA2(1'b1),
                .CEB1           (1'b1), .CEB2(1'b1),
                .CEC            (1'b0), .CED(1'b0), .CEAD(1'b0),
                .CEM            (1'b1), .CEP(1'b1),
                .CEINMODE       (1'b0), .CECTRL(1'b0), .CEALUMODE(1'b0), .CECARRYIN(1'b0),
                .RSTA           (1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTD(1'b0),
                .RSTM           (1'b0), .RSTP(1'b0),
                .RSTINMODE      (1'b0), .RSTCTRL(1'b0), .RSTALUMODE(1'b0), .RSTALLCARRYIN(1'b0),
                .P              (p_b_raw),
                .PCOUT          (),
                .ACOUT(), .BCOUT(), .CARRYOUT(), .CARRYCASCOUT(),
                .MULTSIGNOUT(), .OVERFLOW(), .UNDERFLOW(), .PATTERNBDETECT(), .PATTERNDETECT(), .XOROUT()
            );

            assign dsp_b_p[dk] = $signed(p_b_raw);
        end
    endgenerate

    // Stage 4a (FF): Parallel unbiased dual shift using pre-registered half_i16_d4/half_i8_d4/sh_p7_d4
    logic signed [47:0] s4a_sh16 [8];
    logic signed [47:0] s4a_sh8  [8];

    always_ff @(posedge clk) begin
        for (int k = 0; k < 8; k++) begin
            s4a_sh16[k] <= (dsp_b_p[k] + half_i16_d4) >>> sh_d4;
            s4a_sh8[k]  <= (dsp_b_p[k] + half_i8_d4)  >>> sh_p7_d4;
        end
    end

    // Stage 4b (FF): Saturate + optional ReLU (2 LUT levels @ 250 MHz!)
    always_ff @(posedge clk) begin
        for (int k = 0; k < 8; k++) begin
            logic signed [15:0] c16;
            logic signed [47:0] src8;
            logic signed [7:0]  c8;

            if (s4a_sh16[k] > 48'sd32767)       c16 = 16'sd32767;
            else if (s4a_sh16[k] < -48'sd32767) c16 = -16'sd32767;
            else                                c16 = s4a_sh16[k][15:0];
            dsp_out_i16[k] <= (relu_d5 && c16[15]) ? 16'sd0 : c16;

            // AVG_I16 uses s4a_sh16 (>>>res_sh); RES_DUAL uses s4a_sh8 (>>>(res_sh+7))!
            src8 = avg_d5 ? s4a_sh16[k] : s4a_sh8[k];
            if (src8 > 48'sd127)        c8 = 8'sd127;
            else if (src8 < -48'sd127)  c8 = -8'sd127;
            else                        c8 = src8[7:0];
            dsp_out_i8[k] <= (relu_d5 && c8[7]) ? 8'sd0 : c8;
        end
    end

    // =========================================================================
    // 3. u_vec_lut16: 16 x RAMB18E2 = 8 BRAM36 (READ_LATENCY=2, 0 DSP, 16ch/cyc)
    //    8 dual-port BRAM18 for Table A (2 lanes/BRAM18) + 8 for Table B
    //    Pipeline: addr -> 2-cyc BRAM -> FF(17b sum) -> FF((sum+64)>>>7 + clamp/ReLU)
    // =========================================================================
    logic signed [15:0] lut_qa [16];
    logic signed [15:0] lut_qb [16];

    genvar li;
    generate
        for (li = 0; li < 8; li++) begin : gen_vec_lut16
            wire [7:0] addr_a0 = lut_a_wr_en ? lut_a_wr_addr : (lut16_in_a[2*li]     ^ 8'h80);
            wire [7:0] addr_a1 =                               (lut16_in_a[2*li + 1] ^ 8'h80);
            wire [7:0] addr_b0 = lut_b_wr_en ? lut_b_wr_addr : (lut16_in_b[2*li]     ^ 8'h80);
            wire [7:0] addr_b1 =                               (lut16_in_b[2*li + 1] ^ 8'h80);
            logic [15:0] qa0, qa1, qb0, qb1;

            xpm_memory_tdpram #(
                .ADDR_WIDTH_A        (8),
                .ADDR_WIDTH_B        (8),
                .BYTE_WRITE_WIDTH_A  (16),
                .BYTE_WRITE_WIDTH_B  (16),
                .CLOCKING_MODE       ("common_clock"),
                .ECC_MODE            ("no_ecc"),
                .MEMORY_OPTIMIZATION ("true"),
                .MEMORY_PRIMITIVE    ("block"),
                .MEMORY_SIZE         (4096),     // 256 x 16b = 1 RAMB18E2
                .READ_DATA_WIDTH_A   (16),
                .READ_DATA_WIDTH_B   (16),
                .READ_LATENCY_A      (2),
                .READ_LATENCY_B      (2),
                .WRITE_DATA_WIDTH_A  (16),
                .WRITE_DATA_WIDTH_B  (16),
                .WRITE_MODE_A        ("read_first"),
                .WRITE_MODE_B        ("read_first")
            ) u_lut16_a (
                .clka(clk), .clkb(clk), .rsta(1'b0), .rstb(1'b0),
                .ena(1'b1), .enb(1'b1), .regcea(1'b1), .regceb(1'b1),
                .wea(lut_a_wr_en), .web(1'b0),
                .addra(addr_a0), .addrb(addr_a1),
                .dina(lut_a_wr_data), .dinb(16'd0),
                .douta(qa0), .doutb(qa1),
                .injectdbiterra(1'b0), .injectsbiterra(1'b0),
                .injectdbiterrb(1'b0), .injectsbiterrb(1'b0),
                .dbiterra(), .sbiterra(), .dbiterrb(), .sbiterrb(), .sleep(1'b0)
            );

            xpm_memory_tdpram #(
                .ADDR_WIDTH_A        (8),
                .ADDR_WIDTH_B        (8),
                .BYTE_WRITE_WIDTH_A  (16),
                .BYTE_WRITE_WIDTH_B  (16),
                .CLOCKING_MODE       ("common_clock"),
                .ECC_MODE            ("no_ecc"),
                .MEMORY_OPTIMIZATION ("true"),
                .MEMORY_PRIMITIVE    ("block"),
                .MEMORY_SIZE         (4096),     // 256 x 16b = 1 RAMB18E2
                .READ_DATA_WIDTH_A   (16),
                .READ_DATA_WIDTH_B   (16),
                .READ_LATENCY_A      (2),
                .READ_LATENCY_B      (2),
                .WRITE_DATA_WIDTH_A  (16),
                .WRITE_DATA_WIDTH_B  (16),
                .WRITE_MODE_A        ("read_first"),
                .WRITE_MODE_B        ("read_first")
            ) u_lut16_b (
                .clka(clk), .clkb(clk), .rsta(1'b0), .rstb(1'b0),
                .ena(1'b1), .enb(1'b1), .regcea(1'b1), .regceb(1'b1),
                .wea(lut_b_wr_en), .web(1'b0),
                .addra(addr_b0), .addrb(addr_b1),
                .dina(lut_b_wr_data), .dinb(16'd0),
                .douta(qb0), .doutb(qb1),
                .injectdbiterra(1'b0), .injectsbiterra(1'b0),
                .injectdbiterrb(1'b0), .injectsbiterrb(1'b0),
                .dbiterra(), .sbiterra(), .dbiterrb(), .sbiterrb(), .sleep(1'b0)
            );

            assign lut_qa[2*li]     = $signed(qa0);
            assign lut_qa[2*li + 1] = $signed(qa1);
            assign lut_qb[2*li]     = $signed(qb0);
            assign lut_qb[2*li + 1] = $signed(qb1);
        end
    endgenerate

    logic               lv_d1, lv_d2, lv_d3;
    logic               lr_d1, lr_d2, lr_d3;
    logic signed [16:0] lut_sum17 [16];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lv_d1 <= 1'b0; lv_d2 <= 1'b0; lv_d3 <= 1'b0;
            lr_d1 <= 1'b0; lr_d2 <= 1'b0; lr_d3 <= 1'b0;
            lut16_vld_out <= 1'b0;
        end else begin
            lv_d1 <= lut16_vld_in;  lv_d2 <= lv_d1; lv_d3 <= lv_d2;
            lr_d1 <= lut16_relu_en; lr_d2 <= lr_d1; lr_d3 <= lr_d2;
            lut16_vld_out <= lv_d3;
        end
    end

    always_ff @(posedge clk) begin
        for (int k = 0; k < 16; k++) begin
            // Stage 3 (FF): 17-bit signed sum
            lut_sum17[k] <= {lut_qa[k][15], lut_qa[k]} + {lut_qb[k][15], lut_qb[k]};

            // Stage 4 (FF): (sum + 64) >>> 7 + saturate + optional ReLU
            begin
                logic signed [16:0] shv;
                logic signed [7:0]  cl;
                shv = (lut_sum17[k] + 17'sd64) >>> 7;
                if (shv > 17'sd127)        cl = 8'sd127;
                else if (shv < -17'sd127)  cl = -8'sd127;
                else                       cl = shv[7:0];
                lut16_out[k] <= (lr_d3 && cl[7]) ? 8'sd0 : cl;
            end
        end
    end

    // =========================================================================
    // 4. 8-Pixel Parallel MaxPool3x3_s2 Engine (0 DSP, 2 px/cyc x 4 beats drain)
    // =========================================================================
    logic signed [7:0] mp_acc  [8][16];
    logic signed [7:0] mp_snap [8][16];
    logic              mp_drain_active;
    logic [1:0]        mp_drain_cnt;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mp_drain_active <= 1'b0;
            mp_drain_cnt    <= 2'd0;
            mp_out_valid    <= 1'b0;
            mp_out_pair_idx <= 2'd0;
        end else begin
            mp_out_valid    <= mp_drain_active;
            mp_out_pair_idx <= mp_drain_cnt;

            if (mp_vld_in && mp_cmt) begin
                mp_drain_active <= 1'b1;
                mp_drain_cnt    <= 2'd0;
            end else if (mp_drain_active) begin
                if (mp_drain_cnt == 2'd3) begin
                    mp_drain_active <= 1'b0;
                    mp_drain_cnt    <= 2'd0;
                end else begin
                    mp_drain_cnt <= mp_drain_cnt + 2'd1;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (mp_vld_in) begin
            for (int p = 0; p < 8; p++) begin
                for (int k = 0; k < 16; k++) begin
                    logic signed [7:0] nxt_m;
                    nxt_m = mp_clr ? mp_in[p][k] : ((mp_in[p][k] > mp_acc[p][k]) ? mp_in[p][k] : mp_acc[p][k]);
                    mp_acc[p][k] <= nxt_m;
                    if (mp_cmt) begin
                        mp_snap[p][k] <= nxt_m;
                    end
                end
            end
        end
        if (mp_drain_active) begin
            for (int k = 0; k < 16; k++) begin
                mp_out_word[0][8*k +: 8] <= mp_snap[{mp_drain_cnt, 1'b0}][k];
                mp_out_word[1][8*k +: 8] <= mp_snap[{mp_drain_cnt, 1'b1}][k];
            end
        end
    end

endmodule
