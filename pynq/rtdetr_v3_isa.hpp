// =============================================================================
// rtdetr_v3_isa.hpp
// Canonical V3.0 ("RTD6") Hardware Autonomy ISA, CSR Map & 256-Bit Cmd Builders
// 100% bit-for-bit synchronized with hw/rtl/rtdetr_v3_isa.svh!
// =============================================================================
#pragma once
#include <cstdint>
#include <cstring>

namespace rtdetr_v3 {

static constexpr uint32_t IP_ID_VAL          = 0x52544436u; // "RTD6"
static constexpr uint32_t CMD_BRAM_DEPTH     = 4096u;
static constexpr uint32_t AXI_MAX_BURST      = 64u;

// AXI4-Lite CSR Byte Offsets
static constexpr uint32_t REG_IP_ID            = 0x00u;
static constexpr uint32_t REG_GEOM             = 0x04u;
static constexpr uint32_t REG_CTRL             = 0x08u;
static constexpr uint32_t REG_STATUS           = 0x0Cu;
static constexpr uint32_t REG_C_MODE           = 0x10u;
static constexpr uint32_t REG_C_OHW            = 0x14u;
static constexpr uint32_t REG_C_IHW            = 0x18u;
static constexpr uint32_t REG_C_BASES          = 0x1Cu;
static constexpr uint32_t REG_C_PBASE          = 0x20u;
static constexpr uint32_t REG_C_VSCALE         = 0x24u;
static constexpr uint32_t REG_W_CFG            = 0x28u;
static constexpr uint32_t REG_DIN_CFG          = 0x2Cu;
static constexpr uint32_t REG_DIN_BEATS        = 0x30u;
static constexpr uint32_t REG_DOUT_CFG         = 0x34u;
static constexpr uint32_t REG_DOUT_BEATS       = 0x38u;
static constexpr uint32_t REG_CYCLE_CNT        = 0x3Cu;
static constexpr uint32_t REG_TOTAL_CYCLES     = 0x40u;
static constexpr uint32_t REG_C_DST_CFG        = 0x44u;
static constexpr uint32_t REG_BASE0_LO         = 0x48u;
static constexpr uint32_t REG_BASE0_HI         = 0x4Cu;
static constexpr uint32_t REG_BASE1_LO         = 0x50u;
static constexpr uint32_t REG_BASE1_HI         = 0x54u;
static constexpr uint32_t REG_BASE2_LO         = 0x58u;
static constexpr uint32_t REG_BASE2_HI         = 0x5Cu;
static constexpr uint32_t REG_BASE3_LO         = 0x60u;
static constexpr uint32_t REG_BASE3_HI         = 0x64u;
static constexpr uint32_t REG_CMD_PC_RANGE     = 0x68u;
static constexpr uint32_t REG_CMD_LOAD_ADDR_LO = 0x6Cu;
static constexpr uint32_t REG_CMD_LOAD_ADDR_HI = 0x70u;
static constexpr uint32_t REG_WDOG_LIMIT       = 0x74u;
static constexpr uint32_t REG_AXI_DBG          = 0x78u;
static constexpr uint32_t REG_MAN_DOUT_ADDR_LO = 0x7Cu;
static constexpr uint32_t REG_MAN_DOUT_ADDR_HI = 0x80u;

// REG_CTRL bits
static constexpr uint32_t CTRL_START_C        = (1u << 0);
static constexpr uint32_t CTRL_SOFT_RST       = (1u << 1);
static constexpr uint32_t CTRL_IRQ_EN         = (1u << 2);
static constexpr uint32_t CTRL_CLR_TOT_CYC    = (1u << 3);
static constexpr uint32_t CTRL_START_W        = (1u << 4);
static constexpr uint32_t CTRL_START_DIN      = (1u << 5);
static constexpr uint32_t CTRL_START_DOUT     = (1u << 6);
static constexpr uint32_t CTRL_CMD_START      = (1u << 7);
static constexpr uint32_t CTRL_CMD_LOAD_START = (1u << 8);
static constexpr uint32_t CTRL_CLR_ERR        = (1u << 9);

// REG_STATUS bits
static constexpr uint32_t STAT_C_BUSY         = (1u << 0);
static constexpr uint32_t STAT_C_DONE         = (1u << 1);
static constexpr uint32_t STAT_W_BUSY         = (1u << 2);
static constexpr uint32_t STAT_W_DONE         = (1u << 3);
static constexpr uint32_t STAT_DIN_BUSY       = (1u << 4);
static constexpr uint32_t STAT_DIN_DONE       = (1u << 5);
static constexpr uint32_t STAT_DOUT_BUSY      = (1u << 6);
static constexpr uint32_t STAT_DOUT_DONE      = (1u << 7);
static constexpr uint32_t STAT_CMD_BUSY       = (1u << 8);
static constexpr uint32_t STAT_CMD_DONE       = (1u << 9);
static constexpr uint32_t STAT_AXI_QUIESCED   = (1u << 10);
static constexpr uint32_t STAT_ERR_URAM_CONF  = (1u << 11);
static constexpr uint32_t STAT_ERR_WDOG       = (1u << 12);
static constexpr uint32_t STAT_ERR_AXI_RESP   = (1u << 13);
static constexpr uint32_t STAT_CMD_LOAD_BUSY  = (1u << 14);
static constexpr uint32_t STAT_CMD_LOAD_DONE  = (1u << 15);

// 256-bit Micro-Instruction Opcodes
enum Opcode : uint32_t {
    OP_NOP_BARRIER = 0u,
    OP_LOAD_W      = 1u,
    OP_DIN         = 2u,
    OP_COMPUTE     = 3u,
    OP_DOUT        = 4u,
};

// Wait-mask flags
static constexpr uint32_t WAIT_NONE = 0x0u;
static constexpr uint32_t WAIT_C    = 0x1u;
static constexpr uint32_t WAIT_W    = 0x2u;
static constexpr uint32_t WAIT_DIN  = 0x4u;
static constexpr uint32_t WAIT_DOUT = 0x8u;
static constexpr uint32_t WAIT_ALL  = 0xFu;

// CMD_LOAD_W 4-bit targets
enum WTarget : uint32_t {
    WTGT_WBUF0       = 0u,
    WTGT_WBUF1       = 1u,
    WTGT_IBUF0       = 2u,
    WTGT_IBUF1       = 3u,
    WTGT_PARAM       = 4u,
    WTGT_SILU_LUT    = 5u,
    WTGT_DIN_LUT     = 6u,
    WTGT_VEC_LUT16_A = 7u,
    WTGT_VEC_LUT16_B = 8u,
    WTGT_VALID_MASK  = 9u,
};

// CMD_DIN Pack Modes
enum PackMode : uint32_t {
    PACK_RAW     = 0u,
    PACK_RGB3    = 1u,
    PACK_DENSE8Z = 2u,
};

// CMD_COMPUTE op modes
enum ComputeOp : uint32_t {
    COP_PE_SP24      = 0u,
    COP_PE_DENSE     = 1u,
    COP_VEC_LUT16    = 2u,
    COP_VEC_AVG_I16  = 3u,
    COP_VEC_RES_DUAL = 4u,
    COP_VEC_MAXPOOL  = 5u,
};

struct V3Cmd256 {
    uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};
static_assert(sizeof(V3Cmd256) == 32, "V3Cmd256 must be exactly 256 bits (32 bytes)");

// Builder: CMD_NOP_BARRIER / End Segment
static inline V3Cmd256 make_cmd_barrier(uint32_t wait_mask, bool end_seg = false) {
    V3Cmd256 c{};
    c.w[0] = (OP_NOP_BARRIER & 7u) | ((wait_mask & 0xFu) << 3) | (end_seg ? (1u << 7) : 0u);
    return c;
}

// Builder: CMD_LOAD_W (1 to 3 sub-transfers relative to BASE[base_sel])
static inline V3Cmd256 make_cmd_load_w(
    uint32_t wait_mask, uint32_t base_sel, uint32_t n_subs,
    uint32_t tgt0, uint32_t off0_beats, uint32_t len0_beats, uint32_t dst0 = 0u,
    uint32_t tgt1 = 0u, uint32_t off1_beats = 0u, uint32_t len1_beats = 0u, uint32_t dst1 = 0u,
    uint32_t tgt2 = 0u, uint32_t off2_beats = 0u, uint32_t len2_beats = 0u, uint32_t dst2 = 0u
) {
    V3Cmd256 c{};
    const uint32_t n_enc = (n_subs > 0u) ? ((n_subs - 1u) & 3u) : 0u;
    c.w[0] = (OP_LOAD_W & 7u) | ((wait_mask & 0xFu) << 3) | ((base_sel & 3u) << 8)
           | (n_enc << 10) | ((tgt0 & 0xFu) << 12) | ((tgt1 & 0xFu) << 16) | ((tgt2 & 0xFu) << 20);
    c.w[1] = (off0_beats & 0xFFFFFFu) | ((len0_beats & 0xFFu) << 24);
    c.w[2] = ((len0_beats >> 8) & 0xFFu) | ((off1_beats & 0xFFFFFFu) << 8);
    c.w[3] = (len1_beats & 0xFFFFu) | ((len2_beats & 0xFFFFu) << 16);
    c.w[4] = (off2_beats & 0xFFFFFFu);
    c.w[5] = (dst0 & 0xFFFu) | ((dst1 & 0xFFFu) << 12);
    c.w[6] = (dst2 & 0xFFFu);
    return c;
}

// Builder: CMD_DIN (2D strided read + Zero-Pack + LUT + Upsample2x + ValidMask)
static inline V3Cmd256 make_cmd_din(
    uint32_t wait_mask, uint32_t base_sel, uint32_t ddr_beat_off,
    uint32_t dst_pool, uint32_t pack_mode, bool lut_en, bool up2x, bool valid_mask_en,
    uint32_t src_row_beats, uint32_t ddr_row_stride_beats,
    uint32_t dst_base, uint32_t width_px, uint32_t ch_blks,
    uint32_t dst_rstride, uint32_t dst_ch_blks, uint32_t dst_cb_off,
    uint32_t num_rows, uint32_t y_start = 0u, uint32_t tok_base = 0u
) {
    V3Cmd256 c{};
    c.w[0] = (OP_DIN & 7u) | ((wait_mask & 0xFu) << 3) | ((base_sel & 3u) << 8)
           | ((dst_pool & 1u) << 10) | ((pack_mode & 3u) << 11)
           | (lut_en ? (1u << 13) : 0u) | (up2x ? (1u << 14) : 0u) | (valid_mask_en ? (1u << 15) : 0u);
    c.w[1] = (ddr_beat_off & 0x0FFFFFFFu);
    c.w[2] = (ddr_row_stride_beats & 0xFFFFu) | ((src_row_beats & 0xFFFFu) << 16);
    c.w[3] = (dst_base & 0xFFFu) | ((width_px & 0x7FFu) << 12) | ((ch_blks & 0xFFu) << 23);
    c.w[4] = (dst_rstride & 0x7FFu) | ((dst_ch_blks & 0xFFu) << 11) | ((dst_cb_off & 0xFFu) << 19);
    c.w[5] = (num_rows & 0xFFFu) | ((y_start & 0xFFFu) << 12);
    c.w[6] = (tok_base & 0x3FFFu);
    return c;
}

// Builder: CMD_COMPUTE (PE_SP24 / PE_DENSE / VEC_LUT16 / VEC_AVG_I16 / VEC_RES_DUAL / VEC_MAXPOOL)
static inline V3Cmd256 make_cmd_compute(
    uint32_t wait_mask,
    uint32_t cop, uint32_t act_mode, bool out_i16, uint32_t src_pool, uint32_t dst_pool, uint32_t w_bank,
    bool sub_op, bool stride2, bool pad_en, uint32_t kh_mode, bool pad_y_dis,
    bool dense_packed, bool vec_relu_en, uint32_t src_b_base, bool en_wr_i16, bool en_wr_i8,
    uint32_t oh, uint32_t ow, uint32_t ih, uint32_t iw, uint32_t ic_blks,
    uint32_t src_base, uint32_t dst_base, uint32_t param_base,
    uint32_t res_m_a, uint32_t res_m_b, uint32_t res_sh, uint32_t src_rstride,
    uint32_t dst_rstride, uint32_t dst_ch_blks, uint32_t dst_cb_off,
    uint32_t dst_base_i8 = 0u
) {
    V3Cmd256 c{};
    c.w[0] = (OP_COMPUTE & 7u) | ((wait_mask & 0xFu) << 3)
           | (dense_packed ? (1u << 11) : 0u) | (vec_relu_en ? (1u << 12) : 0u)
           | ((src_b_base & 0xFFFu) << 13) | (en_wr_i16 ? (1u << 25) : 0u) | (en_wr_i8 ? (1u << 26) : 0u);
    c.w[1] = (cop & 7u) | ((act_mode & 3u) << 3) | (out_i16 ? (1u << 5) : 0u)
           | ((src_pool & 1u) << 6) | ((dst_pool & 1u) << 7) | ((w_bank & 1u) << 8)
           | (sub_op ? (1u << 9) : 0u) | (stride2 ? (1u << 10) : 0u) | (pad_en ? (1u << 11) : 0u)
           | ((kh_mode & 3u) << 12) | (pad_y_dis ? (1u << 15) : 0u);
    c.w[2] = (oh & 0xFFFu) | ((ow & 0xFFFu) << 12) | (0xFFu << 24);
    c.w[3] = (ih & 0xFFFu) | ((iw & 0xFFFu) << 12) | ((ic_blks & 0xFFu) << 24);
    c.w[4] = (src_base & 0xFFFu) | ((dst_base & 0xFFFu) << 12);
    c.w[5] = (param_base & 0x3FFu) | ((res_m_a & 0xFFFFu) << 10);
    c.w[6] = (res_m_b & 0xFFFFu) | ((res_sh & 0x1Fu) << 16) | ((src_rstride & 0x7FFu) << 21);
    if (cop == COP_VEC_RES_DUAL) {
        c.w[7] = (dst_rstride & 0x7FFu) | ((dst_base_i8 & 0xFFFu) << 12);
    } else {
        c.w[7] = (dst_rstride & 0x7FFu) | ((dst_ch_blks & 0xFFu) << 11) | ((dst_cb_off & 0xFFu) << 19);
    }
    return c;
}

// Builder: CMD_DOUT (2D strided DDR write + optional 120-LUT ArgMax20 reduction!)
static inline V3Cmd256 make_cmd_dout(
    uint32_t wait_mask, uint32_t base_sel, uint32_t ddr_beat_off,
    uint32_t src_pool, bool argmax20_en,
    uint32_t dst_row_beats, uint32_t ddr_row_stride_beats,
    uint32_t src_base, uint32_t width_px, uint32_t ch_blks,
    uint32_t src_rstride, uint32_t num_rows, uint32_t total_beats, uint32_t y_start = 0u
) {
    V3Cmd256 c{};
    c.w[0] = (OP_DOUT & 7u) | ((wait_mask & 0xFu) << 3) | ((base_sel & 3u) << 8)
           | ((src_pool & 1u) << 10) | (argmax20_en ? (1u << 11) : 0u);
    c.w[1] = (ddr_beat_off & 0x0FFFFFFFu);
    c.w[2] = (ddr_row_stride_beats & 0xFFFFu) | ((dst_row_beats & 0xFFFFu) << 16);
    c.w[3] = (src_base & 0xFFFu) | ((width_px & 0x7FFu) << 12) | ((ch_blks & 0xFFu) << 23);
    c.w[4] = (src_rstride & 0x7FFu);
    c.w[5] = (num_rows & 0xFFFu) | ((y_start & 0xFFFu) << 12);
    c.w[6] = (total_beats & 0xFFFFFu);
    return c;
}

} // namespace rtdetr_v3
