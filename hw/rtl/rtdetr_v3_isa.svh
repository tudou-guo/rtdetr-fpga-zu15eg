// =============================================================================
// rtdetr_v3_isa.svh
// Canonical V3.0 ("RTD6") Hardware Autonomy ISA, CSR Map & Encoding Constants
// Single Source of Truth shared across RTL, xsim Gate 3-4, and C++ SW Compiler.
// =============================================================================
`ifndef RTDETR_V3_ISA_SVH
`define RTDETR_V3_ISA_SVH

// IP Identification
localparam logic [31:0] V3_IP_ID_VAL       = 32'h5254_4436; // "RTD6" (V3.0 E+)
localparam int          V3_CMD_BRAM_DEPTH  = 4096;          // 4096 x 256b = 32 BRAM36 (128 KB)
localparam int          V3_AXI_MAX_BURST   = 64;            // AxLEN <= 63 (1024 B max burst)

// AXI4-Lite CSR Word Addresses (addr[7:2])
localparam logic [5:0] CSR_IP_ID            = 6'h00; // 0x00 R
localparam logic [5:0] CSR_GEOM             = 6'h01; // 0x04 R
localparam logic [5:0] CSR_CTRL             = 6'h02; // 0x08 RW
localparam logic [5:0] CSR_STATUS           = 6'h03; // 0x0C R
localparam logic [5:0] CSR_C_MODE           = 6'h04; // 0x10 RW (manual debug)
localparam logic [5:0] CSR_C_OHW            = 6'h05; // 0x14 RW
localparam logic [5:0] CSR_C_IHW            = 6'h06; // 0x18 RW
localparam logic [5:0] CSR_C_BASES          = 6'h07; // 0x1C RW
localparam logic [5:0] CSR_C_PBASE          = 6'h08; // 0x20 RW
localparam logic [5:0] CSR_C_VSCALE         = 6'h09; // 0x24 RW
localparam logic [5:0] CSR_W_CFG            = 6'h0A; // 0x28 RW
localparam logic [5:0] CSR_DIN_CFG          = 6'h0B; // 0x2C RW
localparam logic [5:0] CSR_DIN_BEATS        = 6'h0C; // 0x30 RW
localparam logic [5:0] CSR_DOUT_CFG         = 6'h0D; // 0x34 RW
localparam logic [5:0] CSR_DOUT_BEATS       = 6'h0E; // 0x38 RW
localparam logic [5:0] CSR_CYCLE_CNT        = 6'h0F; // 0x3C R
localparam logic [5:0] CSR_TOTAL_CYCLES     = 6'h10; // 0x40 R
localparam logic [5:0] CSR_C_DST_CFG        = 6'h11; // 0x44 RW
localparam logic [5:0] CSR_BASE0_LO         = 6'h12; // 0x48 RW (Weights/LUTs)
localparam logic [5:0] CSR_BASE0_HI         = 6'h13; // 0x4C RW ([7:0])
localparam logic [5:0] CSR_BASE1_LO         = 6'h14; // 0x50 RW (Slot Input / Persist)
localparam logic [5:0] CSR_BASE1_HI         = 6'h15; // 0x54 RW ([7:0])
localparam logic [5:0] CSR_BASE2_LO         = 6'h16; // 0x58 RW (Shared Transient NC Pool)
localparam logic [5:0] CSR_BASE2_HI         = 6'h17; // 0x5C RW ([7:0])
localparam logic [5:0] CSR_BASE3_LO         = 6'h18; // 0x60 RW (Slot Output / Handover)
localparam logic [5:0] CSR_BASE3_HI         = 6'h19; // 0x64 RW ([7:0])
localparam logic [5:0] CSR_CMD_PC_RANGE     = 6'h1A; // 0x68 RW [11:0] pc_start, [27:16] pc_end
localparam logic [5:0] CSR_CMD_LOAD_ADDR_LO = 6'h1B; // 0x6C RW DDR phys[31:0] for cmd_load / manual W/Din
localparam logic [5:0] CSR_CMD_LOAD_ADDR_HI = 6'h1C; // 0x70 RW [7:0] phys[39:32], [28:16] cmd_load_count (1..4096)
localparam logic [5:0] CSR_WDOG_LIMIT       = 6'h1D; // 0x74 RW Watchdog timeout cycles (0=disable)
localparam logic [5:0] CSR_AXI_DBG          = 6'h1E; // 0x78 R  [7:0] wgt_ar, [15:8] din_ar, [23:16] dout_aw, [31:24] dout_b
localparam logic [5:0] CSR_MAN_DOUT_ADDR_LO = 6'h1F; // 0x7C RW Manual Dout phys[31:0]
localparam logic [5:0] CSR_MAN_DOUT_ADDR_HI = 6'h20; // 0x80 RW Manual Dout phys[39:32] ([7:0])

// REG_CTRL bit positions
localparam int CTRL_BIT_START_C        = 0;
localparam int CTRL_BIT_SOFT_RST       = 1;
localparam int CTRL_BIT_IRQ_EN         = 2;
localparam int CTRL_BIT_CLR_TOT_CYC    = 3;
localparam int CTRL_BIT_START_W        = 4;
localparam int CTRL_BIT_START_DIN      = 5;
localparam int CTRL_BIT_START_DOUT     = 6;
localparam int CTRL_BIT_CMD_START      = 7;
localparam int CTRL_BIT_CMD_LOAD_START = 8;
localparam int CTRL_BIT_CLR_ERR        = 9;

// REG_STATUS bit positions
localparam int STAT_BIT_C_BUSY         = 0;
localparam int STAT_BIT_C_DONE         = 1;
localparam int STAT_BIT_W_BUSY         = 2;
localparam int STAT_BIT_W_DONE         = 3;
localparam int STAT_BIT_DIN_BUSY       = 4;
localparam int STAT_BIT_DIN_DONE       = 5;
localparam int STAT_BIT_DOUT_BUSY      = 6;
localparam int STAT_BIT_DOUT_DONE      = 7;
localparam int STAT_BIT_CMD_BUSY       = 8;
localparam int STAT_BIT_CMD_DONE       = 9;
localparam int STAT_BIT_AXI_QUIESCED   = 10;
localparam int STAT_BIT_ERR_URAM_CONF  = 11;
localparam int STAT_BIT_ERR_WDOG       = 12;
localparam int STAT_BIT_ERR_AXI_RESP   = 13;
localparam int STAT_BIT_CMD_LOAD_BUSY  = 14;
localparam int STAT_BIT_CMD_LOAD_DONE  = 15;

// 256-bit Micro-Instruction Opcodes (w[0][2:0])
localparam logic [2:0] V3_OP_NOP_BARRIER = 3'd0;
localparam logic [2:0] V3_OP_LOAD_W      = 3'd1;
localparam logic [2:0] V3_OP_DIN         = 3'd2;
localparam logic [2:0] V3_OP_COMPUTE     = 3'd3;
localparam logic [2:0] V3_OP_DOUT        = 3'd4;

// Wait-mask bits (w[0][6:3])
localparam logic [3:0] V3_WAIT_C    = 4'b0001;
localparam logic [3:0] V3_WAIT_W    = 4'b0010;
localparam logic [3:0] V3_WAIT_DIN  = 4'b0100;
localparam logic [3:0] V3_WAIT_DOUT = 4'b1000;
localparam logic [3:0] V3_WAIT_ALL  = 4'b1111;

// CMD_LOAD_W 4-bit Target IDs
localparam logic [3:0] V3_WTGT_WBUF0       = 4'd0;
localparam logic [3:0] V3_WTGT_WBUF1       = 4'd1;
localparam logic [3:0] V3_WTGT_IBUF0       = 4'd2;
localparam logic [3:0] V3_WTGT_IBUF1       = 4'd3;
localparam logic [3:0] V3_WTGT_PARAM       = 4'd4;
localparam logic [3:0] V3_WTGT_SILU_LUT    = 4'd5;
localparam logic [3:0] V3_WTGT_DIN_LUT     = 4'd6;
localparam logic [3:0] V3_WTGT_VEC_LUT16_A = 4'd7;
localparam logic [3:0] V3_WTGT_VEC_LUT16_B = 4'd8;
localparam logic [3:0] V3_WTGT_VALID_MASK  = 4'd9;

// CMD_DIN Pack Modes (w[0][12:11])
localparam logic [1:0] V3_PACK_RAW      = 2'd0;
localparam logic [1:0] V3_PACK_RGB3     = 2'd1; // 640x3 RGB -> 16B padded [r,g,b,0..0]
localparam logic [1:0] V3_PACK_DENSE8Z  = 2'd2; // 8B -> 16B [8B, 0..0]

// CMD_COMPUTE Operation Modes (w[1][2:0])
localparam logic [2:0] V3_COP_PE_SP24       = 3'd0; // 2:4 Sparse 500 MHz PE
localparam logic [2:0] V3_COP_PE_DENSE      = 3'd1; // Dense W8 500 MHz PE (supports c_dense_packed)
localparam logic [2:0] V3_COP_VEC_LUT16     = 3'd2; // 8-BRAM36 Q8.7 LUT16_A[a]+LUT16_B[b]+64>>>7 (+ReLU)
localparam logic [2:0] V3_COP_VEC_AVG_I16   = 3'd3; // 4-px parallel Q8.7 INT16 AvgPool2x2_s2 * M_avg -> INT8
localparam logic [2:0] V3_COP_VEC_RES_DUAL  = 3'd4; // 8x PCOUT->PCIN Q8.7 dual-tap ResAdd (Pool0 i16 + Pool1 i8)
localparam logic [2:0] V3_COP_VEC_MAXPOOL   = 3'd5; // 8-px parallel MaxPool3x3_s2 (0 DSP)

`endif
