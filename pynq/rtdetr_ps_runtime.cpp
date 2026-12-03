// =============================================================================
// rtdetr_ps_runtime.cpp
// V3.0 ("RTD6") Hardware Autonomy C++/NEON+OpenMP Runtime, Micro-Instruction
// Compiler, Gate 1 Static Hazard Auditor, Bit-Exact V3.0 Simulator & N=3 Pipe
// =============================================================================
#include "rtdetr_v3_isa.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <direct.h>
#endif

#ifdef _WIN32
#define RTDETR_API __declspec(dllexport)
#else
#define RTDETR_API __attribute__((visibility("default")))
#endif

using namespace rtdetr_v3;

namespace {

static inline int default_omp_threads() {
#ifdef _OPENMP
    int t = omp_get_max_threads();
    return (t > 0) ? t : 1;
#else
    return 1;
#endif
}

static constexpr float EXP2_FRAC_LUT[16] = {
    1.02189715f, 1.06714040f, 1.11438674f, 1.16372486f,
    1.21524730f, 1.26905408f, 1.32524313f, 1.38392405f,
    1.44520729f, 1.50920434f, 1.57603728f, 1.64583082f,
    1.71871929f, 1.79483610f, 1.87432506f, 1.95733532f
};

static constexpr int CODE3_I0[6] = {0, 0, 0, 1, 1, 2};
static constexpr int CODE3_I1[6] = {1, 2, 3, 2, 3, 3};

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline float fast_base2_exp(float dx) {
    if (dx < -16.0f) dx = -16.0f;
    float z = dx * 1.4426950408889634f;
    int zi = static_cast<int>(z);
    if (static_cast<float>(zi) > z) --zi;
    float zf = z - static_cast<float>(zi);
    int lut_i = static_cast<int>(zf * 16.0f);
    if (lut_i < 0) lut_i = 0;
    else if (lut_i > 15) lut_i = 15;
    if (-zi >= 24) return 0.0f;
    uint32_t exp_bits = static_cast<uint32_t>(zi + 127) << 23;
    float pow2_int = 0.0f;
    std::memcpy(&pow2_int, &exp_bits, sizeof(float));
    return EXP2_FRAC_LUT[lut_i] * pow2_int;
}

#if defined(__aarch64__)
// 100% bit-identical 4-wide NEON version of fast_base2_exp (uses ARMv8 FCVTMS floor!)
static inline float32x4_t fast_base2_exp_x4(float32x4_t dx) {
    dx = vmaxq_f32(dx, vdupq_n_f32(-16.0f));
    float32x4_t z = vmulq_n_f32(dx, 1.4426950408889634f);
    int32x4_t zi = vcvtmq_s32_f32(z);
    float32x4_t zf = vsubq_f32(z, vcvtq_f32_s32(zi));
    int32x4_t lut_i = vcvtq_s32_f32(vmulq_n_f32(zf, 16.0f));
    lut_i = vminq_s32(vmaxq_s32(lut_i, vdupq_n_s32(0)), vdupq_n_s32(15));
    uint32x4_t ok = vcgtq_s32(zi, vdupq_n_s32(-24));
    uint32x4_t exp_bits = vreinterpretq_u32_s32(vshlq_n_s32(vaddq_s32(zi, vdupq_n_s32(127)), 23));
    float32x4_t pow2_int = vreinterpretq_f32_u32(vandq_u32(exp_bits, ok));
    alignas(16) int32_t idx[4];
    vst1q_s32(idx, lut_i);
    alignas(16) float lut_v[4] = {
        EXP2_FRAC_LUT[idx[0]], EXP2_FRAC_LUT[idx[1]], EXP2_FRAC_LUT[idx[2]], EXP2_FRAC_LUT[idx[3]]
    };
    return vmulq_f32(vld1q_f32(lut_v), pow2_int);
}
#endif

static inline int8_t quant_sym_i8(float v, float inv_scale) {
    float q = std::nearbyintf(v * inv_scale);
    if (q > 127.0f) return 127;
    if (q < -127.0f) return -127;
    return static_cast<int8_t>(static_cast<int>(q));
}

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float inv_sigmoid_f(float x) {
    if (x < 1e-5f) x = 1e-5f;
    else if (x > 1.0f - 1e-5f) x = 1.0f - 1e-5f;
    return std::log(x / (1.0f - x));
}

static inline void hw_mem_barrier() {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static inline size_t aarch64_dcache_line_size() {
#if defined(__aarch64__)
    static size_t ls = 0;
    if (ls == 0) {
        uint64_t ctr = 0;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
        ls = static_cast<size_t>(4u) << ((ctr >> 16) & 0xFu);
        if (ls < 16u || ls > 256u) ls = 64u;
    }
    return ls;
#else
    return 64u;
#endif
}

static inline void dcache_clean_range(const void* ptr, size_t nbytes, int omp_t = 1) {
#if defined(__aarch64__)
    if (!ptr || nbytes == 0) return;
    const size_t step = aarch64_dcache_line_size();
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~(step - 1u);
    const uintptr_t end   = (reinterpret_cast<uintptr_t>(ptr) + nbytes + step - 1u) & ~(step - 1u);
    const size_t n_lines  = (end - start) / step;
    asm volatile("dsb ish" ::: "memory");
#ifdef _OPENMP
    if (omp_t > 1 && n_lines >= 1024u) {
        #pragma omp parallel num_threads(omp_t)
        {
            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();
            const size_t i0 = (n_lines * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
            const size_t i1 = (n_lines * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
            for (size_t i = i0; i < i1; ++i) {
                uintptr_t a = start + i * step;
                asm volatile("dc cvac, %0" :: "r"(a) : "memory");
            }
            asm volatile("dsb sy" ::: "memory");
        }
        return;
    }
#else
    (void)omp_t; (void)n_lines;
#endif
    for (uintptr_t a = start; a < end; a += step) {
        asm volatile("dc cvac, %0" :: "r"(a) : "memory");
    }
    asm volatile("dsb sy" ::: "memory");
#else
    (void)ptr; (void)nbytes; (void)omp_t;
    hw_mem_barrier();
#endif
}

static inline void dcache_clean_inv_range(void* ptr, size_t nbytes, int omp_t = 1) {
#if defined(__aarch64__)
    if (!ptr || nbytes == 0) return;
    const size_t step = aarch64_dcache_line_size();
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~(step - 1u);
    const uintptr_t end   = (reinterpret_cast<uintptr_t>(ptr) + nbytes + step - 1u) & ~(step - 1u);
    const size_t n_lines  = (end - start) / step;
    asm volatile("dsb ish" ::: "memory");
#ifdef _OPENMP
    if (omp_t > 1 && n_lines >= 1024u) {
        #pragma omp parallel num_threads(omp_t)
        {
            const int tid = omp_get_thread_num();
            const int nt  = omp_get_num_threads();
            const size_t i0 = (n_lines * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
            const size_t i1 = (n_lines * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
            for (size_t i = i0; i < i1; ++i) {
                uintptr_t a = start + i * step;
                asm volatile("dc civac, %0" :: "r"(a) : "memory");
            }
            asm volatile("dsb sy" ::: "memory");
        }
        return;
    }
#else
    (void)omp_t; (void)n_lines;
#endif
    for (uintptr_t a = start; a < end; a += step) {
        asm volatile("dc civac, %0" :: "r"(a) : "memory");
    }
    asm volatile("dsb sy" ::: "memory");
#else
    (void)ptr; (void)nbytes; (void)omp_t;
    hw_mem_barrier();
#endif
}

// Adaptive power-of-2 x-group channel stride (exact match to rtdetr_accel_top.sv::calc_x_off)
static inline uint32_t x_grp_words_for(uint32_t ch_blks) {
    if (ch_blks <= 2u)  return 2u;
    if (ch_blks <= 4u)  return 4u;
    if (ch_blks <= 8u)  return 8u;
    if (ch_blks <= 16u) return 16u;
    return 32u;
}

static inline uint32_t calc_x_off_sim(uint32_t x, uint32_t ch_blks) {
    uint32_t xg = (x >> 4) & 0x7Fu;
    if (ch_blks <= 2u)  return xg << 1;
    if (ch_blks <= 4u)  return xg << 2;
    if (ch_blks <= 8u)  return xg << 3;
    if (ch_blks <= 16u) return xg << 4;
    return xg << 5;
}

static inline uint32_t uram_row_stride(uint32_t width_px, uint32_t ch_blks) {
    if (width_px <= 16u) return ch_blks;
    uint32_t n_xg = (width_px + 15u) >> 4;
    return n_xg * x_grp_words_for(ch_blks);
}

static inline void calc_dual_m_sh(double ka, double kb, uint32_t& out_ma, uint32_t& out_mb, uint32_t& out_sh) {
    double mx = std::max(std::fabs(ka), std::fabs(kb));
    if (mx < 1e-12) { out_ma = 0u; out_mb = 0u; out_sh = 14u; return; }
    uint32_t sh = 14u;
    while (sh > 1u && mx * static_cast<double>(1u << sh) > 16383.0) --sh;
    while (sh < 20u && mx * static_cast<double>(1u << (sh + 1u)) <= 16383.0) ++sh;
    int64_t ma = static_cast<int64_t>(std::llround(ka * static_cast<double>(1u << sh)));
    int64_t mb = static_cast<int64_t>(std::llround(kb * static_cast<double>(1u << sh)));
    if (ma > 32767) ma = 32767; else if (ma < -32767) ma = -32767;
    if (mb > 32767) mb = 32767; else if (mb < -32767) mb = -32767;
    out_ma = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(ma)));
    out_mb = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(mb)));
    out_sh = sh;
}

static inline void calc_avg_i16_m_sh(double s_next, double s_avg, uint32_t& out_ma, uint32_t& out_sh) {
    double k_avg = 0.25 * s_next / s_avg;
    uint32_t sh_avg = 14u; // res_sh = sh_avg + 7 <= 27 (fits 5-bit res_sh)
    while (sh_avg > 1u && std::fabs(k_avg) * static_cast<double>(1u << sh_avg) > 16383.0) --sh_avg;
    while (sh_avg < 20u && std::fabs(k_avg) * static_cast<double>(1u << (sh_avg + 1u)) <= 16383.0) ++sh_avg;
    int64_t ma = static_cast<int64_t>(std::llround(k_avg * static_cast<double>(1u << sh_avg)));
    if (ma > 32767) ma = 32767; else if (ma < -32767) ma = -32767;
    out_ma = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(ma)));
    out_sh = sh_avg + 7u;
}

static inline void make_dir_if_needed(const std::string& p) {
#ifdef __linux__
    mkdir(p.c_str(), 0755);
#else
    _mkdir(p.c_str());
#endif
}

// =============================================================================
// C-ABI Descriptors
// =============================================================================
struct HwBenchTileDesc {
    uint32_t param_off;
    uint32_t param_bytes;
    uint32_t w0_off;
    uint32_t w0_bytes;
    uint32_t w1_off;
    uint32_t w1_bytes;
};

struct HwLayerMetaDesc {
    int32_t  layer_id;
    uint8_t  is_conv;
    uint8_t  is_sparse;
    uint8_t  is_dw7;
    uint8_t  out_i16;
    uint16_t co;
    uint16_t ci;
    uint8_t  kh;
    uint8_t  stride;
    uint8_t  pad;
    uint8_t  pad0;
    float    in_scale;
    float    out_scale;
    uint32_t tile_start;
    uint32_t tile_count;
    uint32_t dw_w_off;
    uint32_t dw_p_off;
    uint32_t ln_g_off;
    uint32_t ln_b_off;
    float    ln_eps;
};

struct HwBenchStats {
    uint64_t hw_total_cycles;
    double   wall_ms;
    int32_t  status;
};

struct HwInferStats {
    uint64_t hw_total_cycles;
    double   pl_compute_ms;
    double   dma_din_ms;
    double   dma_dout_ms;
    double   im2col_ms;
    double   ps_ops_ms;
    double   total_wall_ms;
    int32_t  status;
};

struct HwV3EngineInfo {
    uint32_t ip_id;
    uint32_t num_slots;
    uint32_t total_cmds;
    uint32_t num_segments;
    uint32_t lut_pool_bytes;
    int32_t  gate1_hazards;
    uint32_t req_trans_bytes;
    uint32_t req_slot_in_bytes;
    uint32_t req_slot_out_bytes;
    uint32_t req_cmd_bytes;
};

// =============================================================================
// 4-Base CMA Memory Layout Constants (All 64-Byte Cache-Line Aligned!)
// =============================================================================
namespace V3Mem {
// BASE1 (slot_in_cma[slot], cacheable=True, 5,832,704 B = 5.56 MB)
static constexpr uint32_t B1_RGB_IN      = 0u;          // 640*640*3 = 1,228,800 B
static constexpr uint32_t B1_P3_IN       = 1228800u;    // 80*80*256 = 1,638,400 B
static constexpr uint32_t B1_P4_IN       = 2867200u;    // 40*40*256 =   409,600 B
static constexpr uint32_t B1_P5_IN       = 3276800u;    // 20*20*256 =   102,400 B
static constexpr uint32_t B1_LFM_IN      = 3379200u;    // 400*256   =   102,400 B
static constexpr uint32_t B1_DEC_IN      = 3481600u;    // 65,536 B (max 112*512=57,344)
static constexpr uint32_t B1_SCORE_I8    = 3547136u;    // 8400*256  = 2,150,400 B
static constexpr uint32_t B1_TOTAL_BYTES = 5767168u;    // 5.50 MB (>= 5,697,536)

// BASE2 (shared_trans_cma, cacheable=False NC, 9,437,184 B = 9.00 MB)
// Seg 1 (Stem + Backbone S0..S3):
static constexpr uint32_t B2_CONV1_1     = 0u;          // 320*320*32 = 3,276,800 B
static constexpr uint32_t B2_CONV1_2     = 3276800u;    // 320*320*32 = 3,276,800 B
static constexpr uint32_t B2_MP0         = 6553600u;    // 160*160*64 = 1,638,400 B
static constexpr uint32_t B2_RES0_I16    = 0u;          // max 160*160*64*2 = 3,276,800 B
static constexpr uint32_t B2_BLK0_Q      = 3276800u;    // max 160*160*64   = 1,638,400 B
static constexpr uint32_t B2_STAGE_NEXT  = 4915200u;    // max 160*160*64   = 1,638,400 B
static constexpr uint32_t B2_STAGE_AVG   = 8192000u;    // max  80*80*64    =   409,600 B
// Seg 2 (CCFM + Decoder input_proj -> a_mem_i8):
static constexpr uint32_t B2_LAT0        = 0u;          // 20*20*256 =   102,400 B
static constexpr uint32_t B2_LAT1        = 102400u;     // 40*40*256 =   409,600 B
static constexpr uint32_t B2_CSP_C1      = 512000u;     // 80*80*128 =   819,200 B
static constexpr uint32_t B2_CSP_C2      = 1331200u;    // 80*80*128 =   819,200 B
static constexpr uint32_t B2_P3          = 2150400u;    // 80*80*256 = 1,638,400 B
static constexpr uint32_t B2_DS0         = 3788800u;    // 40*40*256 =   409,600 B
static constexpr uint32_t B2_P4          = 4198400u;    // 40*40*256 =   409,600 B
static constexpr uint32_t B2_A_MEM_I8    = 4608000u;    // 8400*256  = 2,150,400 B
static constexpr uint32_t B2_TOTAL_BYTES = 9437184u;    // 9.00 MB (>= 8,601,600)

// BASE3 (slot_out_cma[slot], cacheable=True, 11,534,336 B = 11.00 MB)
static constexpr uint32_t B3_VAL_I8_0    = 0u;          // 8400*256  = 2,150,400 B
static constexpr uint32_t B3_VAL_I8_1    = 2150400u;    // 8400*256  = 2,150,400 B
static constexpr uint32_t B3_VAL_I8_2    = 4300800u;    // 8400*256  = 2,150,400 B
static constexpr uint32_t B3_ENC_PROJ16  = 6451200u;    // 8*8400*64 = 4,300,800 B
static constexpr uint32_t B3_ARGMAX20    = 10752000u;   // 8400*4=33,600 (pad 33,664 B)
static constexpr uint32_t B3_LFM_OUT     = 10785664u;   // 400*768   =   307,200 B
static constexpr uint32_t B3_DEC_OUT_0   = 11092864u;   // 131,072 B (max 16*7168=114,688)
static constexpr uint32_t B3_DEC_OUT_1   = 11223936u;   // 131,072 B
static constexpr uint32_t B3_TOTAL_BYTES = 11534336u;   // 11.00 MB (>= 11,355,008)

static constexpr uint32_t CMD_BUF_BYTES  = CMD_BRAM_DEPTH * sizeof(V3Cmd256); // 131,072 B
static constexpr uint32_t LUT_HEADROOM   = 65536u; // 64 KB appended after weights_hw_v2.bin
} // namespace V3Mem

// =============================================================================
// Segment Identifiers (Compiled once into u_cmd_bram <= 4096 cmds)
// =============================================================================
enum V3SegId : int {
    SEG_BACKBONE_ENCPROJ = 0,
    SEG_LFM0_INPROJ,
    SEG_LFM0_OUTPROJ,
    SEG_LFM0_FFN,
    SEG_LFM1_INPROJ,
    SEG_LFM1_OUTPROJ,
    SEG_LFM1_FFN,
    SEG_CCFM_ENC_VALPROJ,
    SEG_ENC_SCORE_ARGMAX,
    SEG_DEC_ENC_BBOX0,
    SEG_DEC_ENC_BBOX1,
    SEG_DEC_ENC_BBOX2,
    SEG_DEC_QP0,
    SEG_DEC_QP1,
    SEG_DEC_L0_QK,
    SEG_DEC_L0_V,
    SEG_DEC_L0_OUT,
    SEG_DEC_L0_OA,
    SEG_DEC_L0_CAOUT,
    SEG_DEC_L0_FFN,
    SEG_DEC_L0_BB0,
    SEG_DEC_L0_BB1,
    SEG_DEC_L0_BB2,
    SEG_DEC_L1_QK,
    SEG_DEC_L1_V,
    SEG_DEC_L1_OUT,
    SEG_DEC_L1_OA,
    SEG_DEC_L1_CAOUT,
    SEG_DEC_L1_FFN,
    SEG_DEC_L1_BB0,
    SEG_DEC_L1_BB1,
    SEG_DEC_L1_BB2,
    SEG_DEC_L2_QK,
    SEG_DEC_L2_V,
    SEG_DEC_L2_OUT,
    SEG_DEC_L2_OA,
    SEG_DEC_L2_CAOUT,
    SEG_DEC_L2_FFN,
    SEG_DEC_L2_BB0,
    SEG_DEC_L2_BB1,
    SEG_DEC_L2_BB2,
    SEG_DEC_SCORE2,
    SEG_COUNT
};

struct V3SegRange {
    uint32_t pc_start = 0u;
    uint32_t pc_end   = 0u;
    bool     valid    = false;
};

// =============================================================================
// Static LUT Pool in BASE0 (Deduplicated 256B LUT8, 512B LUT16, 1056B ValidMask)
// =============================================================================
struct V3StaticLutPool {
    uint32_t base_byte_off = 0u;
    uint32_t cap_bytes     = 0u;
    uint32_t cur_byte_off  = 0u;
    uint8_t* wgt_base_virt = nullptr;
    std::unordered_map<std::string, uint32_t> cache_beat_off;

    void init(uint8_t* wgt_virt, uint32_t start_off, uint32_t total_wgt_size) {
        wgt_base_virt = wgt_virt;
        base_byte_off = (start_off + 63u) & ~63u;
        cur_byte_off  = base_byte_off;
        cap_bytes     = total_wgt_size;
        cache_beat_off.clear();
    }

    uint32_t used_bytes() const { return cur_byte_off - base_byte_off; }

    uint32_t add_blob(const std::string& key, const void* data, uint32_t nbytes) {
        auto it = cache_beat_off.find(key);
        if (it != cache_beat_off.end()) return it->second;
        uint32_t aligned_n = (nbytes + 15u) & ~15u;
        if (cur_byte_off + aligned_n > cap_bytes) return 0xFFFFFFFFu;
        uint32_t off = cur_byte_off;
        std::memcpy(wgt_base_virt + off, data, nbytes);
        if (aligned_n > nbytes) std::memset(wgt_base_virt + off + nbytes, 0, aligned_n - nbytes);
        cur_byte_off += aligned_n;
        uint32_t beat = off >> 4;
        cache_beat_off[key] = beat;
        return beat;
    }

    // act_kind: 0=identity rescale, 1=relu rescale, 2=silu rescale
    uint32_t get_lut8_beat(int act_kind, float src_scale, float dst_scale) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "L8_%d_%.8g_%.8g", act_kind,
                      static_cast<double>(src_scale), static_cast<double>(dst_scale));
        auto it = cache_beat_off.find(buf);
        if (it != cache_beat_off.end()) return it->second;
        int8_t lut[256];
        const float inv_dst = 1.0f / dst_scale;
        for (int q = -128; q <= 127; ++q) {
            float v = static_cast<float>(q) * src_scale;
            if (act_kind == 1 && v < 0.0f) v = 0.0f;
            else if (act_kind == 2) v = silu_f(v);
            lut[q + 128] = quant_sym_i8(v, inv_dst);
        }
        return add_blob(buf, lut, 256u);
    }

    // act_kind: 0=linear (q*s/out*128), 2=silu (silu(q*s)/out*128)
    uint32_t get_lut16_beat(int act_kind, float src_scale, float dst_scale) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "L16_%d_%.8g_%.8g", act_kind,
                      static_cast<double>(src_scale), static_cast<double>(dst_scale));
        auto it = cache_beat_off.find(buf);
        if (it != cache_beat_off.end()) return it->second;
        int16_t lut[256];
        const double inv_dst = 1.0 / static_cast<double>(dst_scale);
        for (int q = -128; q <= 127; ++q) {
            double v = static_cast<double>(q) * static_cast<double>(src_scale);
            if (act_kind == 2) v = v / (1.0 + std::exp(-v));
            int64_t q16 = static_cast<int64_t>(std::llround(v * inv_dst * 128.0));
            if (q16 > 32767) q16 = 32767; else if (q16 < -32767) q16 = -32767;
            lut[q + 128] = static_cast<int16_t>(q16);
        }
        return add_blob(buf, lut, 512u);
    }

    uint32_t add_valid_mask(const uint8_t* mask, int n_tokens) {
        uint8_t packed[1056]; // 66 beats * 16B = 1056 B >= ceil(8400/8)=1050 B
        std::memset(packed, 0, sizeof(packed));
        for (int t = 0; t < n_tokens && t < 8448; ++t) {
            if (mask[t]) packed[t >> 3] |= static_cast<uint8_t>(1u << (t & 7));
        }
        return add_blob("VALID_MASK_8400", packed, 1056u);
    }
};

// =============================================================================
// Bit-Exact V3.0 Instruction-Level Functional Simulator (use_sim == 1)
// Mirrors rtdetr_v3_isa.svh, cmd_fetcher.sv, axi_m_rd_engine.sv,
// axi_m_wr_engine.sv, vec_post_unit.sv, pe_tile_core_v2.sv 100% bit-for-bit!
// =============================================================================
struct SimStateV3 {
    std::vector<uint8_t> wbuf[2];
    std::vector<uint8_t> ibuf[2];
    std::vector<uint8_t> param;
    std::vector<uint8_t> pool[2];
    int8_t   silu_lut[256]      = {};
    int8_t   din_lut[256]       = {};
    int16_t  vec_lut16_a[256]   = {};
    int16_t  vec_lut16_b[256]   = {};
    uint8_t  valid_mask[1056]   = {};
    std::vector<V3Cmd256> cmd_bram;
    uint8_t* base_ptr[4]        = {nullptr, nullptr, nullptr, nullptr};
    uint32_t base_len[4]        = {0, 0, 0, 0};
    uint64_t total_cycles       = 0;

    SimStateV3() {
        wbuf[0].assign(4096u * 16u, 0);
        wbuf[1].assign(4096u * 16u, 0);
        ibuf[0].assign(1536u * 16u, 0); // 512 rows * 48B = 1536 beats
        ibuf[1].assign(1536u * 16u, 0);
        param.assign(1024u * 16u, 0);
        pool[0].assign(16u * 4096u * 16u, 0);
        pool[1].assign(16u * 4096u * 16u, 0);
        cmd_bram.resize(CMD_BRAM_DEPTH);
        for (int i = 0; i < 256; ++i) {
            silu_lut[i] = static_cast<int8_t>(i - 128);
            din_lut[i]  = static_cast<int8_t>(i - 128);
        }
        std::memset(valid_mask, 0xFF, sizeof(valid_mask));
    }

    inline uint8_t* pool_word(uint32_t p, uint32_t bank, uint32_t addr) {
        return pool[p & 1u].data() + ((((bank & 15u) << 12) | (addr & 4095u)) << 4);
    }

    inline bool mask_bit(uint32_t tok) const {
        if (tok >= 8448u) return false;
        return ((valid_mask[tok >> 3] >> (tok & 7u)) & 1u) != 0u;
    }

    int exec_load_w(const V3Cmd256& c) {
        uint32_t base_sel = (c.w[0] >> 8) & 3u;
        uint32_t n_subs   = ((c.w[0] >> 10) & 3u) + 1u;
        uint32_t tgt[3]   = {(c.w[0] >> 12) & 0xFu, (c.w[0] >> 16) & 0xFu, (c.w[0] >> 20) & 0xFu};
        uint32_t off[3]   = {
            c.w[1] & 0xFFFFFFu,
            (c.w[2] >> 8) & 0xFFFFFFu,
            c.w[4] & 0xFFFFFFu
        };
        uint32_t len[3]   = {
            ((c.w[1] >> 24) & 0xFFu) | ((c.w[2] & 0xFFu) << 8),
            c.w[3] & 0xFFFFu,
            (c.w[3] >> 16) & 0xFFFFu
        };
        uint32_t dst[3]   = {
            c.w[5] & 0xFFFu,
            (c.w[5] >> 12) & 0xFFFu,
            c.w[6] & 0xFFFu
        };
        if (!base_ptr[base_sel]) return -201;
        for (uint32_t s = 0; s < n_subs && s < 3u; ++s) {
            uint64_t byte_off = static_cast<uint64_t>(off[s]) << 4;
            uint64_t nbytes   = static_cast<uint64_t>(len[s]) << 4;
            if (byte_off + nbytes > base_len[base_sel]) return -202;
            const uint8_t* src = base_ptr[base_sel] + byte_off;
            uint64_t d_off = static_cast<uint64_t>(dst[s]) << 4;
            switch (tgt[s]) {
                case WTGT_WBUF0:       if (d_off + nbytes <= wbuf[0].size()) std::memcpy(wbuf[0].data() + d_off, src, nbytes); break;
                case WTGT_WBUF1:       if (d_off + nbytes <= wbuf[1].size()) std::memcpy(wbuf[1].data() + d_off, src, nbytes); break;
                case WTGT_IBUF0:       if (d_off + nbytes <= ibuf[0].size()) std::memcpy(ibuf[0].data() + d_off, src, nbytes); break;
                case WTGT_IBUF1:       if (d_off + nbytes <= ibuf[1].size()) std::memcpy(ibuf[1].data() + d_off, src, nbytes); break;
                case WTGT_PARAM:       if (d_off + nbytes <= param.size())   std::memcpy(param.data()   + d_off, src, nbytes); break;
                case WTGT_SILU_LUT:    std::memcpy(silu_lut, src, std::min<uint64_t>(nbytes, 256u)); break;
                case WTGT_DIN_LUT:     std::memcpy(din_lut,  src, std::min<uint64_t>(nbytes, 256u)); break;
                case WTGT_VEC_LUT16_A: std::memcpy(vec_lut16_a, src, std::min<uint64_t>(nbytes, 512u)); break;
                case WTGT_VEC_LUT16_B: std::memcpy(vec_lut16_b, src, std::min<uint64_t>(nbytes, 512u)); break;
                case WTGT_VALID_MASK:  std::memcpy(valid_mask,  src, std::min<uint64_t>(nbytes, 1056u)); break;
                default: return -203;
            }
            total_cycles += len[s] + 8u;
        }
        return 0;
    }

    int exec_din(const V3Cmd256& c) {
        uint32_t base_sel      = (c.w[0] >> 8) & 3u;
        uint32_t dst_pool      = (c.w[0] >> 10) & 1u;
        uint32_t pack_mode     = (c.w[0] >> 11) & 3u;
        bool     lut_en        = ((c.w[0] >> 13) & 1u) != 0u;
        bool     up2x          = ((c.w[0] >> 14) & 1u) != 0u;
        bool     valid_mask_en = ((c.w[0] >> 15) & 1u) != 0u;
        uint32_t ddr_beat_off  = c.w[1] & 0x0FFFFFFFu;
        uint32_t ddr_rstride   = c.w[2] & 0xFFFFu;
        uint32_t src_row_beats = (c.w[2] >> 16) & 0xFFFFu;
        uint32_t dst_base      = c.w[3] & 0xFFFu;
        uint32_t width_px      = (c.w[3] >> 12) & 0x7FFu;
        uint32_t ch_blks       = (c.w[3] >> 23) & 0xFFu;
        uint32_t dst_rstride   = c.w[4] & 0x7FFu;
        uint32_t dst_ch_blks   = (c.w[4] >> 11) & 0xFFu;
        uint32_t dst_cb_off    = (c.w[4] >> 19) & 0xFFu;
        uint32_t num_rows      = c.w[5] & 0xFFFu;
        uint32_t y_start       = (c.w[5] >> 12) & 0xFFFu;
        uint32_t tok_base      = c.w[6] & 0x3FFFu;

        if (!base_ptr[base_sel]) return -210;
        if (ddr_rstride == 0u) ddr_rstride = src_row_beats;
        uint32_t eff_dst_ch = (dst_ch_blks == 0u) ? ch_blks : dst_ch_blks;

        auto xform_beat = [&](uint8_t beat[16], uint32_t px_idx) {
            if (lut_en) {
                for (int k = 0; k < 16; ++k) {
                    int8_t v = static_cast<int8_t>(beat[k]);
                    beat[k] = static_cast<uint8_t>(din_lut[static_cast<int>(v) + 128]);
                }
            }
            // Upper zero-forcing strictly AFTER u_din_lut (locked #50)
            if (pack_mode == PACK_RGB3) {
                std::memset(beat + 3, 0, 13);
            } else if (pack_mode == PACK_DENSE8Z) {
                std::memset(beat + 8, 0, 8);
            }
            if (valid_mask_en && !mask_bit(tok_base + px_idx)) {
                std::memset(beat, 0, 16);
            }
        };

        uint32_t px_cnt = 0u;
        for (uint32_t ry = 0; ry < num_rows; ++ry) {
            uint64_t row_byte_off = static_cast<uint64_t>(ddr_beat_off + ry * ddr_rstride) << 4;
            uint64_t row_bytes    = static_cast<uint64_t>(src_row_beats) << 4;
            if (row_byte_off + row_bytes > base_len[base_sel]) return -211;
            const uint8_t* row_src = base_ptr[base_sel] + row_byte_off;

            if (up2x) {
                // Source dimensions in width_px & num_rows; writes 2x in X & Y (#50)
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    uint32_t y_dst = (ry << 1) + dy;
                    uint32_t y_par = ((y_start + y_dst) >> 1) & 1u;
                    uint32_t row_u = (dst_base + y_dst * dst_rstride) & 4095u;
                    for (uint32_t sx = 0; sx < width_px; ++sx) {
                        for (uint32_t cb = 0; cb < ch_blks; ++cb) {
                            uint8_t beat[16];
                            std::memcpy(beat, row_src + ((sx * ch_blks + cb) << 4), 16u);
                            xform_beat(beat, px_cnt);
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                uint32_t x_dst = (sx << 1) + dx;
                                uint32_t bk = (x_dst & 15u) ^ y_par;
                                uint32_t ad = (row_u + calc_x_off_sim(x_dst, eff_dst_ch) + dst_cb_off + cb) & 4095u;
                                std::memcpy(pool_word(dst_pool, bk, ad), beat, 16u);
                            }
                        }
                        ++px_cnt;
                    }
                }
            } else {
                uint32_t y_par = ((y_start + ry) >> 1) & 1u;
                uint32_t row_u = (dst_base + ry * dst_rstride) & 4095u;
                for (uint32_t x = 0; x < width_px; ++x) {
                    uint32_t bk = (x & 15u) ^ y_par;
                    uint32_t x_off = calc_x_off_sim(x, eff_dst_ch);
                    for (uint32_t cb = 0; cb < ch_blks; ++cb) {
                        uint8_t beat[16];
                        if (pack_mode == PACK_RGB3) {
                            std::memset(beat, 0, 16);
                            beat[0] = row_src[x * 3u + 0u];
                            beat[1] = row_src[x * 3u + 1u];
                            beat[2] = row_src[x * 3u + 2u];
                        } else if (pack_mode == PACK_DENSE8Z) {
                            std::memset(beat, 0, 16);
                            std::memcpy(beat, row_src + ((x * ch_blks + cb) << 3), 8u);
                        } else {
                            std::memcpy(beat, row_src + ((x * ch_blks + cb) << 4), 16u);
                        }
                        xform_beat(beat, px_cnt);
                        uint32_t ad = (row_u + x_off + dst_cb_off + cb) & 4095u;
                        std::memcpy(pool_word(dst_pool, bk, ad), beat, 16u);
                    }
                    ++px_cnt;
                }
            }
        }
        total_cycles += static_cast<uint64_t>(num_rows) * src_row_beats * (up2x ? 2u : 1u) + 12u;
        return 0;
    }

    int exec_compute(const V3Cmd256& c, int omp_t) {
        (void)omp_t;
        bool     dense_packed = ((c.w[0] >> 11) & 1u) != 0u;
        bool     vec_relu_en  = ((c.w[0] >> 12) & 1u) != 0u;
        uint32_t src_b_base   = (c.w[0] >> 13) & 0xFFFu;
        bool     en_wr_i16    = ((c.w[0] >> 25) & 1u) != 0u;
        bool     en_wr_i8     = ((c.w[0] >> 26) & 1u) != 0u;

        uint32_t cop          = c.w[1] & 7u;
        uint32_t act_mode     = (c.w[1] >> 3) & 3u;
        bool     out_i16      = ((c.w[1] >> 5) & 1u) != 0u;
        uint32_t src_pool     = (c.w[1] >> 6) & 1u;
        uint32_t dst_pool     = (c.w[1] >> 7) & 1u;
        uint32_t w_bank       = (c.w[1] >> 8) & 1u;
        bool     sub_op       = ((c.w[1] >> 9) & 1u) != 0u;
        bool     stride2      = ((c.w[1] >> 10) & 1u) != 0u;
        bool     pad_en       = ((c.w[1] >> 11) & 1u) != 0u;
        uint32_t kh_mode      = (c.w[1] >> 12) & 3u;
        bool     pad_y_dis    = ((c.w[1] >> 15) & 1u) != 0u;

        uint32_t oh           = c.w[2] & 0xFFFu;
        uint32_t ow           = (c.w[2] >> 12) & 0xFFFu;
        uint32_t ih           = c.w[3] & 0xFFFu;
        uint32_t iw           = (c.w[3] >> 12) & 0xFFFu;
        uint32_t ic_blks      = (c.w[3] >> 24) & 0xFFu;
        uint32_t src_base     = c.w[4] & 0xFFFu;
        uint32_t dst_base     = (c.w[4] >> 12) & 0xFFFu;
        uint32_t param_base   = c.w[5] & 0x3FFu;
        uint32_t res_m_a      = (c.w[5] >> 10) & 0xFFFFu;
        uint32_t res_m_b      = c.w[6] & 0xFFFFu;
        uint32_t res_sh       = (c.w[6] >> 16) & 0x1Fu;
        uint32_t src_rstride  = (c.w[6] >> 21) & 0x7FFu;

        uint32_t dst_rstride  = c.w[7] & 0x7FFu;
        uint32_t dst_ch_blks  = (c.w[7] >> 11) & 0xFFu;
        uint32_t dst_cb_off   = (c.w[7] >> 19) & 0xFFu;
        uint32_t dst_base_i8  = (c.w[7] >> 12) & 0xFFFu;

        if (cop == COP_PE_SP24 || cop == COP_PE_DENSE) {
            const bool is_sparse = (cop == COP_PE_SP24);
            const uint32_t k_side = (kh_mode == 0u) ? 1u : (kh_mode == 1u ? 3u : 7u);
            const uint32_t k_iters = k_side * k_side * ic_blks;
            const uint32_t n_ox_tiles = (ow + 7u) / 8u;
            total_cycles += static_cast<uint64_t>(oh) * n_ox_tiles * std::max<uint32_t>(k_iters, out_i16 ? 16u : 8u) + 36u;

            int64_t c48[32], M[32];
            uint8_t sh[32];
            for (int oc = 0; oc < 32; ++oc) {
                const uint8_t* p = param.data() + ((param_base + static_cast<uint32_t>(oc)) << 4);
                int64_t cr = 0; std::memcpy(&cr, p, 8); cr = (cr << 16) >> 16;
                int16_t mr = 0; std::memcpy(&mr, p + 8, 2);
                c48[oc] = cr; M[oc] = static_cast<int64_t>(mr); sh[oc] = p[10] & 0x1Fu;
            }

            std::vector<int8_t> sp_w0, sp_w1;
            std::vector<uint8_t> sp_i0, sp_i1;
            if (is_sparse) {
                sp_w0.resize(k_iters * 128u); sp_w1.resize(k_iters * 128u);
                sp_i0.resize(k_iters * 128u); sp_i1.resize(k_iters * 128u);
                for (uint32_t r = 0; r < k_iters; ++r) {
                    const uint8_t* wrow = wbuf[w_bank].data() + r * 128u;
                    const uint8_t* irow = ibuf[w_bank].data() + r * 48u;
                    for (int g = 0; g < 4; ++g) {
                        const uint8_t* gb = irow + g * 12;
                        for (int oc = 0; oc < 32; ++oc) {
                            int bp = oc * 3, by = bp >> 3, bo = bp & 7;
                            uint32_t wd = static_cast<uint32_t>(gb[by])
                                        | (by + 1 < 12 ? (static_cast<uint32_t>(gb[by + 1]) << 8) : 0u);
                            int code = (wd >> bo) & 7; if (code > 5) code = 0;
                            uint8_t wb = wrow[g * 32 + oc];
                            int w0 = static_cast<int>(wb & 0xF); if (w0 >= 8) w0 -= 16;
                            int w1 = static_cast<int>((wb >> 4) & 0xF); if (w1 >= 8) w1 -= 16;
                            uint32_t idx = r * 128u + static_cast<uint32_t>(g * 32 + oc);
                            sp_w0[idx] = static_cast<int8_t>(w0);
                            sp_w1[idx] = static_cast<int8_t>(w1);
                            sp_i0[idx] = static_cast<uint8_t>(g * 4 + CODE3_I0[code]);
                            sp_i1[idx] = static_cast<uint8_t>(g * 4 + CODE3_I1[code]);
                        }
                    }
                }
            }

            const uint32_t eff_dst_rs = dst_rstride ? dst_rstride : src_rstride;
            const uint32_t eff_dst_ch = dst_ch_blks ? dst_ch_blks : 2u;
            const uint32_t phys_ic_blks = (!is_sparse && dense_packed) ? ((ic_blks + 1u) >> 1) : ic_blks;
            const int pad_x_i = pad_en ? 1 : 0;
            const int pad_y_i = (pad_en && !pad_y_dis) ? 1 : 0;

            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(omp_t) if(!out_i16 && oh >= 4u)
            #endif
            for (int oy_i = 0; oy_i < static_cast<int>(oh); ++oy_i) {
                uint32_t oy = static_cast<uint32_t>(oy_i);
                uint32_t wb_y = out_i16 ? (oy * n_ox_tiles) : oy;
                uint32_t wb_x = 0u;
                uint32_t wb_row_off = (dst_base + dst_cb_off + wb_y * eff_dst_rs) & 4095u;
                for (uint32_t ox0 = 0; ox0 < ow; ox0 += 8u) {
                    int32_t acc[8][32];
                    std::memset(acc, 0, sizeof(acc));
                    uint32_t wrow_idx = 0u;
                    for (uint32_t kh_c = 0; kh_c < k_side; ++kh_c) {
                        int iy_s = static_cast<int>(stride2 ? (oy << 1) : oy) + static_cast<int>(kh_c) - pad_y_i;
                        bool y_oob = (iy_s < 0) || (iy_s >= static_cast<int>(ih));
                        uint32_t iy_u = y_oob ? 0u : static_cast<uint32_t>(iy_s);
                        uint32_t iy_row_off = (src_base + iy_u * src_rstride) & 4095u;
                        for (uint32_t kw_c = 0; kw_c < k_side; ++kw_c) {
                            for (uint32_t ic = 0; ic < ic_blks; ++ic, ++wrow_idx) {
                                int8_t act_px[8][16];
                                for (uint32_t p = 0; p < 8u; ++p) {
                                    uint32_t px = ox0 + p;
                                    int ix_s = static_cast<int>(stride2 ? (px << 1) : px) + static_cast<int>(kw_c) - pad_x_i;
                                    if (y_oob || ix_s < 0 || ix_s >= static_cast<int>(iw)) {
                                        std::memset(act_px[p], 0, 16);
                                    } else {
                                        uint32_t ix_u = static_cast<uint32_t>(ix_s);
                                        uint32_t bk = (ix_u & 15u) ^ ((iy_u >> 1) & 1u);
                                        uint32_t word_cb = (!is_sparse && dense_packed) ? (ic >> 1) : ic;
                                        uint32_t ad = (iy_row_off + calc_x_off_sim(ix_u, phys_ic_blks) + word_cb) & 4095u;
                                        const uint8_t* wp = pool_word(src_pool, bk, ad);
                                        if (!is_sparse && dense_packed) {
                                            std::memcpy(act_px[p], wp + ((ic & 1u) ? 8u : 0u), 8u);
                                            std::memset(act_px[p] + 8, 0, 8u);
                                        } else {
                                            std::memcpy(act_px[p], wp, 16u);
                                        }
                                    }
                                }
                                if (is_sparse) {
                                    const int8_t*  w0p = sp_w0.data() + wrow_idx * 128u;
                                    const int8_t*  w1p = sp_w1.data() + wrow_idx * 128u;
                                    const uint8_t* i0p = sp_i0.data() + wrow_idx * 128u;
                                    const uint8_t* i1p = sp_i1.data() + wrow_idx * 128u;
                                    for (int g = 0; g < 4; ++g) {
                                        const int base = g * 32;
                                        for (int oc = 0; oc < 32; ++oc) {
                                            int i0 = i0p[base + oc], i1 = i1p[base + oc];
                                            int w0 = w0p[base + oc], w1 = w1p[base + oc];
                                            for (int p = 0; p < 8; ++p) {
                                                acc[p][oc] += static_cast<int32_t>(act_px[p][i0]) * w0
                                                            + static_cast<int32_t>(act_px[p][i1]) * w1;
                                            }
                                        }
                                    }
                                } else {
                                    const int8_t* wlo = reinterpret_cast<const int8_t*>(wbuf[0].data() + wrow_idx * 128u);
                                    const int8_t* whi = reinterpret_cast<const int8_t*>(wbuf[1].data() + wrow_idx * 128u);
                                    for (int g = 0; g < 4; ++g) {
                                        for (int oc = 0; oc < 32; ++oc) {
                                            int w0 = static_cast<int>(wlo[g * 32 + oc]);
                                            int w1 = static_cast<int>(whi[g * 32 + oc]);
                                            for (int p = 0; p < 8; ++p) {
                                                acc[p][oc] += static_cast<int32_t>(act_px[p][g * 2 + 0]) * w0
                                                            + static_cast<int32_t>(act_px[p][g * 2 + 1]) * w1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    int16_t qout[8][32];
                    for (int p = 0; p < 8; ++p) {
                        for (int oc = 0; oc < 32; ++oc) {
                            int64_t shifted = (static_cast<int64_t>(acc[p][oc]) * M[oc] + c48[oc]) >> sh[oc];
                            if (out_i16) {
                                if (shifted > 32767) shifted = 32767; else if (shifted < -32767) shifted = -32767;
                                qout[p][oc] = static_cast<int16_t>(shifted);
                            } else {
                                if (shifted > 127) shifted = 127; else if (shifted < -127) shifted = -127;
                                if (act_mode == 1u && shifted < 0) shifted = 0;
                                else if (act_mode == 2u) shifted = static_cast<int64_t>(silu_lut[static_cast<int>(shifted) + 128]);
                                qout[p][oc] = static_cast<int16_t>(shifted);
                            }
                        }
                    }
                    if (!out_i16) {
                        for (int beat = 0; beat < 8; ++beat) {
                            int pg = beat >> 1, ohf = beat & 1;
                            for (int lp = 0; lp < 2; ++lp) {
                                uint32_t wx = wb_x + static_cast<uint32_t>(lp);
                                if (wx < ow) {
                                    uint32_t bk = (wx & 15u) ^ ((wb_y >> 1) & 1u);
                                    uint32_t ad = (wb_row_off + (calc_x_off_sim(wx, eff_dst_ch) | static_cast<uint32_t>(ohf))) & 4095u;
                                    int8_t* dstw = reinterpret_cast<int8_t*>(pool_word(dst_pool, bk, ad));
                                    int pi = pg * 2 + lp;
                                    for (int lc = 0; lc < 16; ++lc) dstw[lc] = static_cast<int8_t>(qout[pi][ohf * 16 + lc]);
                                }
                            }
                            if (ohf == 1) {
                                if (beat == 7 && wb_x + 2u >= ow) { wb_x = 0u; ++wb_y; wb_row_off = (wb_row_off + eff_dst_rs) & 4095u; }
                                else wb_x += 2u;
                            }
                        }
                    } else {
                        for (int beat = 0; beat < 16; ++beat) {
                            int pi = beat >> 1, ohf = beat & 1;
                            for (int lp = 0; lp < 2; ++lp) {
                                uint32_t wx = wb_x + static_cast<uint32_t>(lp);
                                uint32_t bk = (wx & 15u) ^ ((wb_y >> 1) & 1u);
                                uint32_t ad = (wb_row_off + (calc_x_off_sim(wx, eff_dst_ch) | static_cast<uint32_t>(ohf))) & 4095u;
                                int16_t* dstw = reinterpret_cast<int16_t*>(pool_word(dst_pool, bk, ad));
                                for (int lc = 0; lc < 8; ++lc) dstw[lc] = qout[pi][ohf * 16 + lp * 8 + lc];
                            }
                            if (ohf == 1) {
                                if (wb_x + 2u >= ow) { wb_x = 0u; ++wb_y; wb_row_off = (wb_row_off + eff_dst_rs) & 4095u; }
                                else wb_x += 2u;
                            }
                        }
                    }
                }
            }
            return 0;
        }

        if (cop == COP_VEC_LUT16) {
            const uint32_t eff_dst_rs = dst_rstride ? dst_rstride : src_rstride;
            const uint32_t eff_dst_ch = dst_ch_blks ? dst_ch_blks : ic_blks;
            const uint32_t b_pool = src_pool ^ 1u;
            total_cycles += static_cast<uint64_t>(oh) * ow * ic_blks + 16u;
            for (uint32_t oy = 0; oy < oh; ++oy) {
                uint32_t y_par = (oy >> 1) & 1u;
                for (uint32_t ox = 0; ox < ow; ++ox) {
                    uint32_t bk = (ox & 15u) ^ y_par;
                    uint32_t x_in  = calc_x_off_sim(ox, ic_blks);
                    uint32_t x_out = calc_x_off_sim(ox, eff_dst_ch);
                    for (uint32_t cb = 0; cb < ic_blks; ++cb) {
                        uint32_t ad_a = (src_base   + oy * src_rstride + x_in  + cb) & 4095u;
                        uint32_t ad_b = (src_b_base + oy * src_rstride + x_in  + cb) & 4095u;
                        uint32_t ad_d = (dst_base   + oy * eff_dst_rs  + x_out + dst_cb_off + cb) & 4095u;
                        const int8_t* pa = reinterpret_cast<const int8_t*>(pool_word(src_pool, bk, ad_a));
                        const int8_t* pb = reinterpret_cast<const int8_t*>(pool_word(b_pool,   bk, ad_b));
                        int8_t*       pd = reinterpret_cast<int8_t*>(pool_word(dst_pool, bk, ad_d));
                        for (int k = 0; k < 16; ++k) {
                            int32_t s = (static_cast<int32_t>(vec_lut16_a[static_cast<int>(pa[k]) + 128])
                                       + static_cast<int32_t>(vec_lut16_b[static_cast<int>(pb[k]) + 128]) + 64) >> 7;
                            int32_t lo = vec_relu_en ? 0 : -127;
                            if (s > 127) s = 127; else if (s < lo) s = lo;
                            pd[k] = static_cast<int8_t>(s);
                        }
                    }
                }
            }
            return 0;
        }

        if (cop == COP_VEC_RES_DUAL) {
            const uint32_t b_pool  = src_pool ^ 1u;
            const uint32_t i8_pool = dst_pool ^ 1u;
            const uint32_t b_rstride = sub_op ? dst_rstride : src_rstride;
            const uint32_t b_ch_blks = sub_op ? (ic_blks << 1) : ic_blks;
            const uint32_t i16_ch_blks = ic_blks << 1;
            const int64_t  ma = static_cast<int64_t>(static_cast<int16_t>(res_m_a));
            const int64_t  mb = static_cast<int64_t>(static_cast<int16_t>(res_m_b));
            const int64_t  half16 = (res_sh > 0u) ? (1LL << (res_sh - 1u)) : 0LL;
            const int64_t  half8  = 1LL << (res_sh + 6u);
            total_cycles += static_cast<uint64_t>(oh) * ow * ic_blks * 2u + 20u;
            for (uint32_t oy = 0; oy < oh; ++oy) {
                uint32_t y_par = (oy >> 1) & 1u;
                for (uint32_t ox = 0; ox < ow; ++ox) {
                    uint32_t bk   = (ox & 15u) ^ y_par;
                    uint32_t x_a  = calc_x_off_sim(ox, ic_blks);
                    uint32_t x_b  = calc_x_off_sim(ox, b_ch_blks);
                    uint32_t x_16 = calc_x_off_sim(ox, i16_ch_blks);
                    for (uint32_t cb = 0; cb < ic_blks; ++cb) {
                        uint32_t ad_a = (src_base + oy * src_rstride + x_a + cb) & 4095u;
                        const int8_t* pa = reinterpret_cast<const int8_t*>(pool_word(src_pool, bk, ad_a));
                        int64_t b_ext[16];
                        if (!sub_op) {
                            uint32_t ad_b = (src_b_base + oy * b_rstride + x_b + cb) & 4095u;
                            const int8_t* pb = reinterpret_cast<const int8_t*>(pool_word(b_pool, bk, ad_b));
                            for (int k = 0; k < 16; ++k) b_ext[k] = static_cast<int64_t>(pb[k]) << 7;
                        } else {
                            uint32_t ad_b0 = (src_b_base + oy * b_rstride + x_b + (cb << 1) + 0u) & 4095u;
                            uint32_t ad_b1 = (src_b_base + oy * b_rstride + x_b + (cb << 1) + 1u) & 4095u;
                            const int16_t* pb0 = reinterpret_cast<const int16_t*>(pool_word(b_pool, bk, ad_b0));
                            const int16_t* pb1 = reinterpret_cast<const int16_t*>(pool_word(b_pool, bk, ad_b1));
                            for (int k = 0; k < 8; ++k) {
                                b_ext[k]     = static_cast<int64_t>(pb0[k]);
                                b_ext[k + 8] = static_cast<int64_t>(pb1[k]);
                            }
                        }
                        int16_t out16[16];
                        int8_t  out8[16];
                        for (int k = 0; k < 16; ++k) {
                            int64_t a_ext = static_cast<int64_t>(pa[k]) << 7;
                            int64_t P = a_ext * ma + b_ext[k] * mb;
                            int64_t v16 = (P + half16) >> res_sh;
                            int64_t lo16 = vec_relu_en ? 0 : -32767;
                            if (v16 > 32767) v16 = 32767; else if (v16 < lo16) v16 = lo16;
                            out16[k] = static_cast<int16_t>(v16);

                            int64_t v8 = (P + half8) >> (res_sh + 7u);
                            int64_t lo8 = vec_relu_en ? 0 : -127;
                            if (v8 > 127) v8 = 127; else if (v8 < lo8) v8 = lo8;
                            out8[k] = static_cast<int8_t>(v8);
                        }
                        if (en_wr_i16) {
                            uint32_t ad_d0 = (dst_base + oy * dst_rstride + x_16 + (cb << 1) + 0u) & 4095u;
                            uint32_t ad_d1 = (dst_base + oy * dst_rstride + x_16 + (cb << 1) + 1u) & 4095u;
                            std::memcpy(pool_word(dst_pool, bk, ad_d0), out16,     16u);
                            std::memcpy(pool_word(dst_pool, bk, ad_d1), out16 + 8, 16u);
                        }
                        if (en_wr_i8) {
                            uint32_t ad_d8 = (dst_base_i8 + oy * src_rstride + x_a + cb) & 4095u;
                            std::memcpy(pool_word(i8_pool, bk, ad_d8), out8, 16u);
                        }
                    }
                }
            }
            return 0;
        }

        if (cop == COP_VEC_AVG_I16) {
            const uint32_t in_ch_blks = ic_blks << 1;
            const uint32_t eff_dst_rs = dst_rstride ? dst_rstride : uram_row_stride(ow, ic_blks);
            const uint32_t eff_dst_ch = dst_ch_blks ? dst_ch_blks : ic_blks;
            const int64_t  ma   = static_cast<int64_t>(static_cast<int16_t>(res_m_a));
            const int64_t  half = (res_sh > 0u) ? (1LL << (res_sh - 1u)) : 0LL;
            total_cycles += static_cast<uint64_t>(oh) * ow * ic_blks * 2u + 16u;
            for (uint32_t oy = 0; oy < oh; ++oy) {
                uint32_t d_par = (oy >> 1) & 1u;
                for (uint32_t ox = 0; ox < ow; ++ox) {
                    uint32_t d_bk = (ox & 15u) ^ d_par;
                    uint32_t d_xo = calc_x_off_sim(ox, eff_dst_ch);
                    for (uint32_t cb = 0; cb < ic_blks; ++cb) {
                        int32_t sum18[16];
                        std::memset(sum18, 0, sizeof(sum18));
                        for (uint32_t dy = 0; dy < 2u; ++dy) {
                            uint32_t iy = (oy << 1) + dy;
                            if (iy >= ih) continue;
                            uint32_t s_par = (iy >> 1) & 1u;
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                uint32_t ix = (ox << 1) + dx;
                                if (ix >= iw) continue;
                                uint32_t s_bk = (ix & 15u) ^ s_par;
                                uint32_t s_xo = calc_x_off_sim(ix, in_ch_blks);
                                uint32_t a0 = (src_base + iy * src_rstride + s_xo + (cb << 1) + 0u) & 4095u;
                                uint32_t a1 = (src_base + iy * src_rstride + s_xo + (cb << 1) + 1u) & 4095u;
                                const int16_t* p0 = reinterpret_cast<const int16_t*>(pool_word(src_pool, s_bk, a0));
                                const int16_t* p1 = reinterpret_cast<const int16_t*>(pool_word(src_pool, s_bk, a1));
                                for (int k = 0; k < 8; ++k) {
                                    sum18[k]     += static_cast<int32_t>(p0[k]);
                                    sum18[k + 8] += static_cast<int32_t>(p1[k]);
                                }
                            }
                        }
                        int8_t out8[16];
                        int64_t lo8 = vec_relu_en ? 0 : -127;
                        for (int k = 0; k < 16; ++k) {
                            int64_t v = (static_cast<int64_t>(sum18[k]) * ma + half) >> res_sh;
                            if (v > 127) v = 127; else if (v < lo8) v = lo8;
                            out8[k] = static_cast<int8_t>(v);
                        }
                        uint32_t ad_d = (dst_base + oy * eff_dst_rs + d_xo + dst_cb_off + cb) & 4095u;
                        std::memcpy(pool_word(dst_pool, d_bk, ad_d), out8, 16u);
                    }
                }
            }
            return 0;
        }

        if (cop == COP_VEC_MAXPOOL) {
            const uint32_t eff_dst_rs = dst_rstride ? dst_rstride : uram_row_stride(ow, ic_blks);
            const uint32_t eff_dst_ch = dst_ch_blks ? dst_ch_blks : ic_blks;
            const int pad_x_i = pad_en ? 1 : 0;
            const int pad_y_i = (pad_en && !pad_y_dis) ? 1 : 0;
            total_cycles += static_cast<uint64_t>(oh) * ((ow + 7u) / 8u) * ic_blks * 9u + 16u;
            for (uint32_t oy = 0; oy < oh; ++oy) {
                uint32_t d_par = (oy >> 1) & 1u;
                for (uint32_t ox = 0; ox < ow; ++ox) {
                    uint32_t d_bk = (ox & 15u) ^ d_par;
                    uint32_t d_xo = calc_x_off_sim(ox, eff_dst_ch);
                    for (uint32_t cb = 0; cb < ic_blks; ++cb) {
                        int8_t mx[16];
                        for (int k = 0; k < 16; ++k) mx[k] = -128;
                        for (uint32_t ky = 0; ky < 3u; ++ky) {
                            int iy_s = static_cast<int>(stride2 ? (oy << 1) : oy) + static_cast<int>(ky) - pad_y_i;
                            if (iy_s < 0 || iy_s >= static_cast<int>(ih)) continue;
                            uint32_t iy = static_cast<uint32_t>(iy_s);
                            uint32_t s_par = (iy >> 1) & 1u;
                            for (uint32_t kx = 0; kx < 3u; ++kx) {
                                int ix_s = static_cast<int>(stride2 ? (ox << 1) : ox) + static_cast<int>(kx) - pad_x_i;
                                if (ix_s < 0 || ix_s >= static_cast<int>(iw)) continue;
                                uint32_t ix = static_cast<uint32_t>(ix_s);
                                uint32_t s_bk = (ix & 15u) ^ s_par;
                                uint32_t ad_s = (src_base + iy * src_rstride + calc_x_off_sim(ix, ic_blks) + cb) & 4095u;
                                const int8_t* ps = reinterpret_cast<const int8_t*>(pool_word(src_pool, s_bk, ad_s));
                                for (int k = 0; k < 16; ++k) if (ps[k] > mx[k]) mx[k] = ps[k];
                            }
                        }
                        uint32_t ad_d = (dst_base + oy * eff_dst_rs + d_xo + dst_cb_off + cb) & 4095u;
                        std::memcpy(pool_word(dst_pool, d_bk, ad_d), mx, 16u);
                    }
                }
            }
            return 0;
        }
        return -220;
    }

    int exec_dout(const V3Cmd256& c) {
        uint32_t base_sel      = (c.w[0] >> 8) & 3u;
        uint32_t src_pool      = (c.w[0] >> 10) & 1u;
        bool     argmax20_en   = ((c.w[0] >> 11) & 1u) != 0u;
        uint32_t ddr_beat_off  = c.w[1] & 0x0FFFFFFFu;
        uint32_t ddr_rstride   = c.w[2] & 0xFFFFu;
        uint32_t dst_row_beats = (c.w[2] >> 16) & 0xFFFFu;
        uint32_t src_base      = c.w[3] & 0xFFFu;
        uint32_t width_px      = (c.w[3] >> 12) & 0x7FFu;
        uint32_t ch_blks       = (c.w[3] >> 23) & 0xFFu;
        uint32_t src_rstride   = c.w[4] & 0x7FFu;
        uint32_t num_rows      = c.w[5] & 0xFFFu;
        uint32_t y_start       = (c.w[5] >> 12) & 0xFFFu;
        uint32_t total_beats   = c.w[6] & 0xFFFFFu;

        if (!base_ptr[base_sel]) return -230;
        if (ddr_rstride == 0u) ddr_rstride = dst_row_beats;

        if (!argmax20_en) {
            uint32_t b_emitted = 0u;
            for (uint32_t ry = 0; ry < num_rows; ++ry) {
                uint64_t row_byte_off = static_cast<uint64_t>(ddr_beat_off + ry * ddr_rstride) << 4;
                uint64_t row_bytes    = static_cast<uint64_t>(dst_row_beats) << 4;
                if (row_byte_off + row_bytes > base_len[base_sel]) return -231;
                uint8_t* row_dst = base_ptr[base_sel] + row_byte_off;
                uint32_t y_par   = ((y_start + ry) >> 1) & 1u;
                uint32_t row_u   = (src_base + ry * src_rstride) & 4095u;
                uint32_t rb = 0u;
                for (uint32_t x = 0; x < width_px && rb < dst_row_beats && b_emitted < total_beats; ++x) {
                    uint32_t bk = (x & 15u) ^ y_par;
                    uint32_t x_off = calc_x_off_sim(x, ch_blks);
                    for (uint32_t cb = 0; cb < ch_blks && rb < dst_row_beats && b_emitted < total_beats; ++cb) {
                        uint32_t ad = (row_u + x_off + cb) & 4095u;
                        std::memcpy(row_dst + (rb << 4), pool_word(src_pool, bk, ad), 16u);
                        ++rb;
                        ++b_emitted;
                    }
                }
            }
            total_cycles += total_beats + 12u;
            return 0;
        }

        // 120-LUT ArgMax20 Reduction Mode (#50 item 5)
        // total_beats = URAM read beats (= 4 * n_tok), emits total_beats >> 4 contiguous DDR beats!
        uint32_t out_beats = total_beats >> 4;
        uint64_t out_byte_off = static_cast<uint64_t>(ddr_beat_off) << 4;
        if (out_byte_off + (static_cast<uint64_t>(out_beats) << 4) > base_len[base_sel]) return -232;
        uint32_t* out32 = reinterpret_cast<uint32_t*>(base_ptr[base_sel] + out_byte_off);

        uint32_t x = 0u, y = 0u, cb = 0u;
        uint32_t tok_emitted = 0u;
        int16_t tok_ch[20];
        uint32_t phase = 0u;
        for (uint32_t b = 0; b < total_beats; ++b) {
            uint32_t bk = (x & 15u) ^ (((y_start + y) >> 1) & 1u);
            uint32_t ad = (src_base + y * src_rstride + calc_x_off_sim(x, ch_blks) + cb) & 4095u;
            const int16_t* w16 = reinterpret_cast<const int16_t*>(pool_word(src_pool, bk, ad));
            if (phase == 0u) {
                for (int k = 0; k < 8; ++k) tok_ch[k] = w16[k];          // ch 0..7
            } else if (phase == 1u) {
                for (int k = 0; k < 4; ++k) tok_ch[16 + k] = w16[k];     // ch 16..19
            } else if (phase == 2u) {
                for (int k = 0; k < 8; ++k) tok_ch[8 + k] = w16[k];      // ch 8..15
            } else {
                // phase == 3: ch 24..31 ignored; reduce ch 0..19 with strict tie-break (smaller c wins)
                int16_t best_sc = tok_ch[0];
                uint32_t best_c = 0u;
                for (uint32_t c_idx = 1u; c_idx < 20u; ++c_idx) {
                    if (tok_ch[c_idx] > best_sc) {
                        best_sc = tok_ch[c_idx];
                        best_c  = c_idx;
                    }
                }
                out32[tok_emitted++] = ((best_c & 0xFFu) << 16) | static_cast<uint32_t>(static_cast<uint16_t>(best_sc));
            }
            phase = (phase + 1u) & 3u;
            if (++cb >= ch_blks) {
                cb = 0u;
                if (++x >= width_px) {
                    x = 0u;
                    ++y;
                }
            }
        }
        total_cycles += total_beats + 12u;
        return 0;
    }

    int run_segment(uint32_t pc_start, uint32_t pc_end, int omp_t) {
        if (pc_start > pc_end || pc_end >= cmd_bram.size()) return -240;
        for (uint32_t pc = pc_start; pc <= pc_end; ++pc) {
            const V3Cmd256& c = cmd_bram[pc];
            uint32_t opc = c.w[0] & 7u;
            int rc = 0;
            switch (opc) {
                case OP_NOP_BARRIER:
                    if ((c.w[0] >> 7) & 1u) return 0;
                    break;
                case OP_LOAD_W:  rc = exec_load_w(c); break;
                case OP_DIN:     rc = exec_din(c); break;
                case OP_COMPUTE: rc = exec_compute(c, omp_t); break;
                case OP_DOUT:    rc = exec_dout(c); break;
                default: return -241;
            }
            if (rc != 0) return rc;
        }
        return 0;
    }
};

// =============================================================================
// Gate 1 Static Hazard Auditor (Zero-Hazard Verification on All 4 Engines)
// =============================================================================
struct V3AuditResult {
    int hazards = 0;
    std::vector<std::string> messages;
    void add_err(uint32_t pc, const std::string& msg) {
        ++hazards;
        if (messages.size() < 32u) {
            messages.push_back("PC=" + std::to_string(pc) + ": " + msg);
        }
    }
};

static inline bool ranges_overlap(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    return (a0 < b1) && (b0 < a1);
}

static inline bool ranges_overlap64(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return (a0 < b1) && (b0 < a1);
}

static V3AuditResult audit_v3_program(
    const std::vector<V3Cmd256>& cmds,
    const std::vector<V3SegRange>& segs,
    const uint32_t base_limits[4],
    bool allow_non_end_seg = false
) {
    V3AuditResult res;
    if (cmds.size() > CMD_BRAM_DEPTH) {
        res.add_err(0u, "Total commands exceed CMD_BRAM_DEPTH (4096): " + std::to_string(cmds.size()));
    }
    for (size_t si = 0; si < segs.size(); ++si) {
        const auto& S = segs[si];
        if (!S.valid) continue;
        if (S.pc_start > S.pc_end || S.pc_end >= cmds.size()) {
            res.add_err(S.pc_start, "Invalid segment range for seg " + std::to_string(si));
            continue;
        }
        // Verify segment terminates with barrier(WAIT_ALL, end_seg=1) (or end_seg=0/1 for yield slices)
        const V3Cmd256& last = cmds[S.pc_end];
        const bool is_barrier = ((last.w[0] & 7u) == OP_NOP_BARRIER);
        const bool is_wait_all = (((last.w[0] >> 3) & 0xFu) == WAIT_ALL);
        const bool is_eseg = (((last.w[0] >> 7) & 1u) != 0u);
        if (!is_barrier || !is_wait_all || (!allow_non_end_seg && !is_eseg)) {
            res.add_err(S.pc_end, "Segment does not end with barrier(WAIT_ALL, end_seg=true)");
        }

        // Active engine states within this segment
        bool act_w = false, act_din = false, act_c = false, act_dout = false;
        uint32_t w_tgts = 0u; // bitmask of WTarget 0..9 currently written by W engine

        uint32_t din_pool = 0u, din_lo = 0u, din_hi = 0u;
        bool     din_uses_lut = false, din_uses_vmask = false;

        uint32_t dout_pool = 0u, dout_lo = 0u, dout_hi = 0u;
        uint32_t dout_base_sel = 0u;
        uint64_t dout_ddr_lo = 0u, dout_ddr_hi = 0u;

        uint32_t c_cop = 0u, c_w_bank = 0u;
        uint32_t c_rd_lo[2] = {0u, 0u}, c_rd_hi[2] = {0u, 0u};
        bool     c_reads[2] = {false, false};
        uint32_t c_wr_lo[2] = {0u, 0u}, c_wr_hi[2] = {0u, 0u};
        bool     c_writes[2] = {false, false};
        bool     c_uses_silu = false, c_uses_lut16 = false;

        auto retire = [&](uint32_t mask) {
            if (mask & WAIT_W)    { act_w = false; w_tgts = 0u; }
            if (mask & WAIT_DIN)  { act_din = false; din_uses_lut = false; din_uses_vmask = false; }
            if (mask & WAIT_C)    { act_c = false; c_reads[0] = c_reads[1] = c_writes[0] = c_writes[1] = false; c_uses_silu = c_uses_lut16 = false; }
            if (mask & WAIT_DOUT) { act_dout = false; }
        };

        for (uint32_t pc = S.pc_start; pc <= S.pc_end; ++pc) {
            const V3Cmd256& c = cmds[pc];
            uint32_t opc = c.w[0] & 7u;
            uint32_t wm  = (c.w[0] >> 3) & 0xFu;
            retire(wm);

            if (opc == OP_NOP_BARRIER) {
                if ((c.w[0] >> 7) & 1u) break;
                continue;
            }
            if (opc == OP_LOAD_W) {
                if (act_w) res.add_err(pc, "CMD_LOAD_W re-issued without WAIT_W");
                uint32_t base_sel = (c.w[0] >> 8) & 3u;
                uint32_t n_subs   = ((c.w[0] >> 10) & 3u) + 1u;
                if (n_subs > 3u) res.add_err(pc, "CMD_LOAD_W n_subs > 3");
                uint32_t tgt[3] = {(c.w[0] >> 12) & 0xFu, (c.w[0] >> 16) & 0xFu, (c.w[0] >> 20) & 0xFu};
                uint32_t off[3] = {c.w[1] & 0xFFFFFFu, (c.w[2] >> 8) & 0xFFFFFFu, c.w[4] & 0xFFFFFFu};
                uint32_t len[3] = {((c.w[1] >> 24) & 0xFFu) | ((c.w[2] & 0xFFu) << 8), c.w[3] & 0xFFFFu, (c.w[3] >> 16) & 0xFFFFu};
                uint32_t mask_t = 0u;
                for (uint32_t k = 0; k < n_subs && k < 3u; ++k) {
                    if (len[k] == 0u) res.add_err(pc, "CMD_LOAD_W len==0");
                    if (tgt[k] > WTGT_VALID_MASK) res.add_err(pc, "CMD_LOAD_W invalid target");
                    else mask_t |= (1u << tgt[k]);
                    uint64_t b0 = static_cast<uint64_t>(off[k]) << 4;
                    uint64_t b1 = b0 + (static_cast<uint64_t>(len[k]) << 4);
                    if (b1 > base_limits[base_sel]) res.add_err(pc, "CMD_LOAD_W DDR OOB");
                }
                // Check conflicts with active C or DIN
                if (act_c) {
                    if (c_cop == COP_PE_SP24) {
                        uint32_t forbidden = (1u << (c_w_bank ? WTGT_WBUF1 : WTGT_WBUF0))
                                           | (1u << (c_w_bank ? WTGT_IBUF1 : WTGT_IBUF0))
                                           | (1u << WTGT_PARAM)
                                           | (c_uses_silu ? (1u << WTGT_SILU_LUT) : 0u);
                        if (mask_t & forbidden) res.add_err(pc, "CMD_LOAD_W conflicts with active COP_PE_SP24 bank/param/lut");
                    } else if (c_cop == COP_PE_DENSE) {
                        uint32_t forbidden = (1u << WTGT_WBUF0) | (1u << WTGT_WBUF1) | (1u << WTGT_PARAM)
                                           | (c_uses_silu ? (1u << WTGT_SILU_LUT) : 0u);
                        if (mask_t & forbidden) res.add_err(pc, "CMD_LOAD_W conflicts with active COP_PE_DENSE");
                    } else if (c_uses_lut16 && (mask_t & ((1u << WTGT_VEC_LUT16_A) | (1u << WTGT_VEC_LUT16_B)))) {
                        res.add_err(pc, "CMD_LOAD_W conflicts with active COP_VEC_LUT16");
                    }
                }
                if (act_din) {
                    if (din_uses_lut && (mask_t & (1u << WTGT_DIN_LUT))) res.add_err(pc, "CMD_LOAD_W conflicts with active DIN_LUT");
                    if (din_uses_vmask && (mask_t & (1u << WTGT_VALID_MASK))) res.add_err(pc, "CMD_LOAD_W conflicts with active VALID_MASK");
                }
                act_w = true;
                w_tgts = mask_t;
            } else if (opc == OP_DIN) {
                if (act_din) res.add_err(pc, "CMD_DIN re-issued without WAIT_DIN");
                uint32_t base_sel      = (c.w[0] >> 8) & 3u;
                uint32_t dp            = (c.w[0] >> 10) & 1u;
                bool     lut_en        = ((c.w[0] >> 13) & 1u) != 0u;
                bool     up2x          = ((c.w[0] >> 14) & 1u) != 0u;
                bool     vmask_en      = ((c.w[0] >> 15) & 1u) != 0u;
                uint32_t ddr_beat_off  = c.w[1] & 0x0FFFFFFFu;
                uint32_t ddr_rstride   = c.w[2] & 0xFFFFu;
                uint32_t src_row_beats = (c.w[2] >> 16) & 0xFFFFu;
                uint32_t dst_base      = c.w[3] & 0xFFFu;
                uint32_t width_px      = (c.w[3] >> 12) & 0x7FFu;
                uint32_t ch_blks       = (c.w[3] >> 23) & 0xFFu;
                uint32_t dst_rstride   = c.w[4] & 0x7FFu;
                uint32_t dst_ch_blks   = (c.w[4] >> 11) & 0xFFu;
                uint32_t num_rows      = c.w[5] & 0xFFFu;
                if (ddr_rstride == 0u) ddr_rstride = src_row_beats;
                uint32_t eff_dst_ch = dst_ch_blks ? dst_ch_blks : ch_blks;
                uint32_t eff_w = up2x ? (width_px << 1) : width_px;
                uint32_t eff_h = up2x ? (num_rows << 1) : num_rows;
                if (eff_w > 16u && eff_dst_ch > 32u) res.add_err(pc, "CMD_DIN eff_dst_ch > 32 with width_px > 16");
                uint32_t lo = dst_base;
                uint32_t hi = dst_base + eff_h * dst_rstride;
                if (hi > 4096u) res.add_err(pc, "CMD_DIN URAM OOB: hi=" + std::to_string(hi));
                uint64_t ddr_lo = static_cast<uint64_t>(ddr_beat_off) << 4;
                uint64_t ddr_hi = ddr_lo + (static_cast<uint64_t>((num_rows > 0u ? (num_rows - 1u) : 0u) * ddr_rstride + src_row_beats) << 4);
                if (ddr_hi > base_limits[base_sel]) res.add_err(pc, "CMD_DIN DDR OOB");
                if (act_w) {
                    if (lut_en && (w_tgts & (1u << WTGT_DIN_LUT))) res.add_err(pc, "CMD_DIN lut_en while W loads DIN_LUT");
                    if (vmask_en && (w_tgts & (1u << WTGT_VALID_MASK))) res.add_err(pc, "CMD_DIN valid_mask while W loads VALID_MASK");
                }
                if (act_c) {
                    if (c_cop == COP_VEC_RES_DUAL) res.add_err(pc, "CMD_DIN concurrent with COP_VEC_RES_DUAL");
                    if (c_writes[dp]) res.add_err(pc, "CMD_DIN write-port conflict with C on same pool");
                    if (c_reads[dp] && ranges_overlap(lo, hi, c_rd_lo[dp], c_rd_hi[dp])) {
                        res.add_err(pc, "CMD_DIN URAM WAR overlap with active C reader");
                    }
                }
                if (act_dout) {
                    if (dout_pool == dp && ranges_overlap(lo, hi, dout_lo, dout_hi)) {
                        res.add_err(pc, "CMD_DIN URAM WAR overlap with active DOUT");
                    }
                    if (dout_base_sel == base_sel && ranges_overlap64(ddr_lo, ddr_hi, dout_ddr_lo, dout_ddr_hi)) {
                        res.add_err(pc, "CMD_DIN DDR RAW hazard with active DOUT (missing WAIT_DOUT)");
                    }
                }
                act_din = true;
                din_pool = dp; din_lo = lo; din_hi = hi;
                din_uses_lut = lut_en; din_uses_vmask = vmask_en;
            } else if (opc == OP_COMPUTE) {
                if (act_c) res.add_err(pc, "CMD_COMPUTE re-issued without WAIT_C");
                bool     dense_packed = ((c.w[0] >> 11) & 1u) != 0u;
                uint32_t src_b_base   = (c.w[0] >> 13) & 0xFFFu;
                bool     en_wr_i16    = ((c.w[0] >> 25) & 1u) != 0u;
                bool     en_wr_i8     = ((c.w[0] >> 26) & 1u) != 0u;
                uint32_t cop          = c.w[1] & 7u;
                uint32_t act_mode     = (c.w[1] >> 3) & 3u;
                bool     out_i16      = ((c.w[1] >> 5) & 1u) != 0u;
                uint32_t sp           = (c.w[1] >> 6) & 1u;
                uint32_t dp           = (c.w[1] >> 7) & 1u;
                uint32_t wb           = (c.w[1] >> 8) & 1u;
                bool     sub_op       = ((c.w[1] >> 9) & 1u) != 0u;
                uint32_t oh           = c.w[2] & 0xFFFu;
                uint32_t ow           = (c.w[2] >> 12) & 0xFFFu;
                uint32_t ih           = c.w[3] & 0xFFFu;
                uint32_t iw           = (c.w[3] >> 12) & 0xFFFu;
                uint32_t ic_blks      = (c.w[3] >> 24) & 0xFFu;
                uint32_t src_base     = c.w[4] & 0xFFFu;
                uint32_t dst_base     = (c.w[4] >> 12) & 0xFFFu;
                uint32_t src_rs       = (c.w[6] >> 21) & 0x7FFu;
                uint32_t dst_rs       = c.w[7] & 0x7FFu;
                uint32_t dst_ch       = (c.w[7] >> 11) & 0xFFu;
                uint32_t dst_base_i8  = (c.w[7] >> 12) & 0xFFFu;

                if (oh == 0u || ow == 0u || ih == 0u || iw == 0u || ic_blks == 0u) {
                    res.add_err(pc, "CMD_COMPUTE zero dimension");
                }
                bool rd[2] = {false, false}, wr[2] = {false, false};
                uint32_t rlo[2] = {0u, 0u}, rhi[2] = {0u, 0u};
                uint32_t wlo[2] = {0u, 0u}, whi[2] = {0u, 0u};

                if (cop == COP_PE_SP24 || cop == COP_PE_DENSE) {
                    uint32_t phys_ic = (cop == COP_PE_DENSE && dense_packed) ? ((ic_blks + 1u) >> 1) : ic_blks;
                    if (iw > 16u && phys_ic > 32u) res.add_err(pc, "COP_PE phys_ic > 32 with iw > 16");
                    uint32_t eff_drs = dst_rs ? dst_rs : src_rs;
                    uint32_t eff_dch = dst_ch ? dst_ch : 2u;
                    if (ow > 16u && eff_dch > 32u) res.add_err(pc, "COP_PE dst_ch > 32 with ow > 16");
                    uint32_t out_rows = out_i16 ? (oh * ((ow + 7u) / 8u)) : oh;
                    rd[sp] = true; rlo[sp] = src_base; rhi[sp] = src_base + ih * src_rs;
                    wr[dp] = true; wlo[dp] = dst_base; whi[dp] = dst_base + out_rows * eff_drs;
                } else if (cop == COP_VEC_LUT16) {
                    uint32_t eff_drs = dst_rs ? dst_rs : src_rs;
                    rd[sp]     = true; rlo[sp]     = src_base;   rhi[sp]     = src_base   + oh * src_rs;
                    rd[sp ^ 1] = true; rlo[sp ^ 1] = src_b_base; rhi[sp ^ 1] = src_b_base + oh * src_rs;
                    wr[dp]     = true; wlo[dp]     = dst_base;   whi[dp]     = dst_base   + oh * eff_drs;
                } else if (cop == COP_VEC_RES_DUAL) {
                    uint32_t b_rs = sub_op ? dst_rs : src_rs;
                    rd[sp]     = true; rlo[sp]     = src_base;   rhi[sp]     = src_base   + oh * src_rs;
                    rd[sp ^ 1] = true; rlo[sp ^ 1] = src_b_base; rhi[sp ^ 1] = src_b_base + oh * b_rs;
                    if (en_wr_i16) { wr[dp]     = true; wlo[dp]     = dst_base;    whi[dp]     = dst_base    + oh * dst_rs; }
                    if (en_wr_i8)  { wr[dp ^ 1] = true; wlo[dp ^ 1] = dst_base_i8; whi[dp ^ 1] = dst_base_i8 + oh * src_rs; }
                } else if (cop == COP_VEC_AVG_I16 || cop == COP_VEC_MAXPOOL) {
                    uint32_t eff_drs = dst_rs ? dst_rs : src_rs;
                    rd[sp] = true; rlo[sp] = src_base; rhi[sp] = src_base + ih * src_rs;
                    wr[dp] = true; wlo[dp] = dst_base; whi[dp] = dst_base + oh * eff_drs;
                } else {
                    res.add_err(pc, "Invalid ComputeOp");
                }

                for (int p = 0; p < 2; ++p) {
                    if (rd[p] && rhi[p] > 4096u) res.add_err(pc, "CMD_COMPUTE read URAM OOB");
                    if (wr[p] && whi[p] > 4096u) res.add_err(pc, "CMD_COMPUTE write URAM OOB");
                    if (rd[p] && wr[p] && ranges_overlap(rlo[p], rhi[p], wlo[p], whi[p])) {
                        res.add_err(pc, "CMD_COMPUTE self-overlap on same URAM pool");
                    }
                }
                if (cop == COP_VEC_RES_DUAL && (act_din || act_dout)) {
                    res.add_err(pc, "COP_VEC_RES_DUAL launched while DIN or DOUT active");
                }
                if (cop == COP_VEC_LUT16 && act_dout) {
                    res.add_err(pc, "COP_VEC_LUT16 launched while DOUT active");
                }
                if (act_din) {
                    if (wr[din_pool]) res.add_err(pc, "CMD_COMPUTE write-port conflict with active DIN");
                    if (rd[din_pool] && ranges_overlap(rlo[din_pool], rhi[din_pool], din_lo, din_hi)) {
                        res.add_err(pc, "CMD_COMPUTE RAW overlap with active DIN");
                    }
                }
                if (act_dout) {
                    if (rd[dout_pool]) res.add_err(pc, "CMD_COMPUTE read-port conflict with active DOUT");
                    if (wr[dout_pool] && ranges_overlap(wlo[dout_pool], whi[dout_pool], dout_lo, dout_hi)) {
                        res.add_err(pc, "CMD_COMPUTE WAR overlap with active DOUT");
                    }
                }
                if (act_w) {
                    if (cop == COP_PE_SP24) {
                        uint32_t need = (1u << (wb ? WTGT_WBUF1 : WTGT_WBUF0))
                                      | (1u << (wb ? WTGT_IBUF1 : WTGT_IBUF0))
                                      | (1u << WTGT_PARAM)
                                      | ((act_mode == 2u) ? (1u << WTGT_SILU_LUT) : 0u);
                        if (w_tgts & need) res.add_err(pc, "COP_PE_SP24 launched while W still loads its bank/param/lut");
                    } else if (cop == COP_PE_DENSE) {
                        uint32_t need = (1u << WTGT_WBUF0) | (1u << WTGT_WBUF1) | (1u << WTGT_PARAM)
                                      | ((act_mode == 2u) ? (1u << WTGT_SILU_LUT) : 0u);
                        if (w_tgts & need) res.add_err(pc, "COP_PE_DENSE launched while W still loads WBUF/PARAM/LUT");
                    } else if (cop == COP_VEC_LUT16) {
                        if (w_tgts & ((1u << WTGT_VEC_LUT16_A) | (1u << WTGT_VEC_LUT16_B))) {
                            res.add_err(pc, "COP_VEC_LUT16 launched while W still loads LUT16");
                        }
                    }
                }
                act_c = true; c_cop = cop; c_w_bank = wb;
                c_uses_silu  = (cop == COP_PE_SP24 || cop == COP_PE_DENSE) && (act_mode == 2u);
                c_uses_lut16 = (cop == COP_VEC_LUT16);
                for (int p = 0; p < 2; ++p) {
                    c_reads[p] = rd[p]; c_rd_lo[p] = rlo[p]; c_rd_hi[p] = rhi[p];
                    c_writes[p] = wr[p]; c_wr_lo[p] = wlo[p]; c_wr_hi[p] = whi[p];
                }
            } else if (opc == OP_DOUT) {
                if (act_dout) res.add_err(pc, "CMD_DOUT re-issued without WAIT_DOUT");
                uint32_t base_sel      = (c.w[0] >> 8) & 3u;
                uint32_t sp            = (c.w[0] >> 10) & 1u;
                bool     argmax20_en   = ((c.w[0] >> 11) & 1u) != 0u;
                uint32_t ddr_beat_off  = c.w[1] & 0x0FFFFFFFu;
                uint32_t ddr_rstride   = c.w[2] & 0xFFFFu;
                uint32_t dst_row_beats = (c.w[2] >> 16) & 0xFFFFu;
                uint32_t src_base      = c.w[3] & 0xFFFu;
                uint32_t width_px      = (c.w[3] >> 12) & 0x7FFu;
                uint32_t ch_blks       = (c.w[3] >> 23) & 0xFFu;
                uint32_t src_rs        = c.w[4] & 0x7FFu;
                uint32_t num_rows      = c.w[5] & 0xFFFu;
                uint32_t total_beats   = c.w[6] & 0xFFFFFu;
                if (ddr_rstride == 0u) ddr_rstride = dst_row_beats;
                if (width_px > 16u && ch_blks > 32u) res.add_err(pc, "CMD_DOUT ch_blks > 32 with width_px > 16");
                uint32_t lo = src_base;
                uint32_t hi = src_base + num_rows * src_rs;
                if (hi > 4096u) res.add_err(pc, "CMD_DOUT URAM OOB");
                uint64_t ddr_lo = static_cast<uint64_t>(ddr_beat_off) << 4;
                uint64_t ddr_hi = argmax20_en
                    ? (ddr_lo + (static_cast<uint64_t>(total_beats >> 4) << 4))
                    : (ddr_lo + (static_cast<uint64_t>((num_rows > 0u ? (num_rows - 1u) : 0u) * ddr_rstride + dst_row_beats) << 4));
                if (ddr_hi > base_limits[base_sel]) res.add_err(pc, "CMD_DOUT DDR OOB");
                if (act_c) {
                    if (c_cop == COP_VEC_RES_DUAL || c_cop == COP_VEC_LUT16) {
                        res.add_err(pc, "CMD_DOUT concurrent with COP_VEC_RES_DUAL/LUT16");
                    }
                    if (c_reads[sp]) res.add_err(pc, "CMD_DOUT read-port conflict with active C");
                    if (c_writes[sp] && ranges_overlap(lo, hi, c_wr_lo[sp], c_wr_hi[sp])) {
                        res.add_err(pc, "CMD_DOUT RAW overlap with active C writer");
                    }
                }
                if (act_din && din_pool == sp && ranges_overlap(lo, hi, din_lo, din_hi)) {
                    res.add_err(pc, "CMD_DOUT RAW overlap with active DIN");
                }
                act_dout = true;
                dout_pool = sp; dout_lo = lo; dout_hi = hi;
                dout_base_sel = base_sel; dout_ddr_lo = ddr_lo; dout_ddr_hi = ddr_hi;
            } else {
                res.add_err(pc, "Unknown opcode");
            }
        }
    }
    return res;
}

// =============================================================================
// Full-Network V3.0 Micro-Instruction Compiler (<= 4096 cmds, 42 segments)
// =============================================================================
struct V3ProgramBuilder {
    const std::vector<HwLayerMetaDesc>& layers;
    const std::vector<HwBenchTileDesc>& tiles;
    const std::unordered_map<std::string, int>& name_to_id;
    V3StaticLutPool& luts;
    std::vector<V3Cmd256> cmds;
    std::vector<V3SegRange> segs;
    std::vector<V3SegRange> bb_slices;
    std::vector<V3SegRange> ccfm_slices;

    // Per-segment on-chip LUT caches (reset on begin_seg & yield points so every slice is self-contained!)
    uint32_t cur_silu_beat  = 0xFFFFFFFFu;
    uint32_t cur_din_beat   = 0xFFFFFFFFu;
    uint32_t cur_l16a_beat  = 0xFFFFFFFFu;
    uint32_t cur_l16b_beat  = 0xFFFFFFFFu;
    bool     vmask_loaded   = false;
    uint32_t vmask_beat     = 0xFFFFFFFFu;

    V3ProgramBuilder(
        const std::vector<HwLayerMetaDesc>& L,
        const std::vector<HwBenchTileDesc>& T,
        const std::unordered_map<std::string, int>& N,
        V3StaticLutPool& P,
        uint32_t vm_beat
    ) : layers(L), tiles(T), name_to_id(N), luts(P), segs(SEG_COUNT), vmask_beat(vm_beat) {}

    int lid(const std::string& name) const {
        auto it = name_to_id.find(name);
        return (it == name_to_id.end()) ? -1 : it->second;
    }

    uint32_t emit(const V3Cmd256& c) {
        uint32_t pc = static_cast<uint32_t>(cmds.size());
        cmds.push_back(c);
        return pc;
    }

    void reset_onchip_caches() {
        cur_silu_beat = cur_din_beat = cur_l16a_beat = cur_l16b_beat = 0xFFFFFFFFu;
        vmask_loaded = false;
    }

    void begin_seg(int seg_id) {
        segs[seg_id].pc_start = static_cast<uint32_t>(cmds.size());
        segs[seg_id].valid = true;
        reset_onchip_caches();
    }

    void end_seg(int seg_id) {
        uint32_t pc = emit(make_cmd_barrier(WAIT_ALL, true));
        segs[seg_id].pc_end = pc;
    }

    // Record a preemptible zero-URAM yield point inside BB/CCFM (end_seg=false -> 0 overhead in 1F full-segment run!)
    void record_yield_point(std::vector<V3SegRange>& slices, uint32_t& slice_start) {
        uint32_t pc_end = emit(make_cmd_barrier(WAIT_ALL, false));
        slices.push_back({slice_start, pc_end, true});
        slice_start = static_cast<uint32_t>(cmds.size());
        reset_onchip_caches();
    }

    void ensure_silu_lut(uint32_t beat, uint32_t wait_mask) {
        if (beat != cur_silu_beat) {
            emit(make_cmd_load_w(wait_mask, 0u, 1u, WTGT_SILU_LUT, beat, 16u, 0u));
            cur_silu_beat = beat;
        }
    }

    void ensure_din_lut(uint32_t beat, uint32_t wait_mask) {
        if (beat != cur_din_beat) {
            emit(make_cmd_load_w(wait_mask, 0u, 1u, WTGT_DIN_LUT, beat, 16u, 0u));
            cur_din_beat = beat;
        }
    }

    void ensure_lut16(uint32_t beat_a, uint32_t beat_b, uint32_t wait_mask) {
        if (beat_a != cur_l16a_beat && beat_b != cur_l16b_beat) {
            emit(make_cmd_load_w(wait_mask, 0u, 2u,
                WTGT_VEC_LUT16_A, beat_a, 32u, 0u,
                WTGT_VEC_LUT16_B, beat_b, 32u, 0u));
            cur_l16a_beat = beat_a; cur_l16b_beat = beat_b;
        } else if (beat_a != cur_l16a_beat) {
            emit(make_cmd_load_w(wait_mask, 0u, 1u, WTGT_VEC_LUT16_A, beat_a, 32u, 0u));
            cur_l16a_beat = beat_a;
        } else if (beat_b != cur_l16b_beat) {
            emit(make_cmd_load_w(wait_mask, 0u, 1u, WTGT_VEC_LUT16_B, beat_b, 32u, 0u));
            cur_l16b_beat = beat_b;
        }
    }

    void ensure_vmask(uint32_t wait_mask) {
        if (!vmask_loaded) {
            emit(make_cmd_load_w(wait_mask, 0u, 1u, WTGT_VALID_MASK, vmask_beat, 66u, 0u));
            vmask_loaded = true;
        }
    }

    // Emit all OC tiles of an INT8 Conv2d/Linear (out_i16 == 0) writing contiguous channels into dst_pool!
    // Uses WBUF0/1 double-buffered ping-pong on sparse layers (sp=1, nt>1) to overlap weight load with PE compute,
    // plus optional mid_din command emitted right after tile 0 launches to overlap DIN || COMPUTE!
    void emit_conv_i8_all_tiles(
        int layer_id,
        uint32_t first_wait_mask,
        uint32_t src_pool, uint32_t src_base, uint32_t src_rstride,
        uint32_t dst_pool, uint32_t dst_base, uint32_t dst_rstride, uint32_t dst_ch_blks, uint32_t dst_cb_base,
        uint32_t oh, uint32_t ow, uint32_t ih, uint32_t iw,
        bool pad_y_dis, uint32_t act_mode, uint32_t silu_lut_beat,
        bool dense_packed = true,
        const V3Cmd256* mid_din = nullptr,
        const V3Cmd256* mid_dout = nullptr
    ) {
        const HwLayerMetaDesc& L = layers[layer_id];
        const HwBenchTileDesc* ts = tiles.data() + L.tile_start;
        const uint32_t nt = L.tile_count;
        const bool sp = (L.is_sparse != 0);
        const uint32_t kh_mode = (L.kh == 1) ? 0u : ((L.kh == 3) ? 1u : 2u);
        const uint32_t ic_blks = sp ? (L.ci / 16u) : ((L.ci <= 8u) ? 1u : (L.ci / 8u));
        const bool eff_dp = (!sp && L.ci > 8u && dense_packed);
        const bool s2 = (L.stride == 2);
        const bool pad_en = (L.pad > 0);

        uint32_t wm_first = first_wait_mask;
        if (act_mode == 2u) {
            ensure_silu_lut(silu_lut_beat, WAIT_C | WAIT_W);
            wm_first |= WAIT_W;
        }

        // Enable WBUF0/1 ping-pong across multi-tile sparse layers with >= 3 KB/tile weight traffic
        // Covers 100% of 3x3 layers (incl. Backbone S3 2.92 MB!), all ci>=256 1x1 layers, CCFM, value_proj & Decoder FFN!
        const bool use_w_pp = (sp && nt > 1u && ((ts[0].w0_bytes + ts[0].w1_bytes) >= 3072u));
        if (sp && use_w_pp) {
            const auto& T0 = ts[0];
            emit(make_cmd_load_w(WAIT_W | WAIT_C, 0u, 3u,
                WTGT_WBUF0, T0.w0_off >> 4, T0.w0_bytes >> 4, 0u,
                WTGT_IBUF0, T0.w1_off >> 4, T0.w1_bytes >> 4, 0u,
                WTGT_PARAM, T0.param_off >> 4, T0.param_bytes >> 4, 0u));
            for (uint32_t ti = 0u; ti < nt; ++ti) {
                const uint32_t wb = ti & 1u;
                uint32_t c_wait = (ti == 0u) ? (wm_first | WAIT_W | WAIT_C) : (WAIT_W | WAIT_C);
                if (ti > 0u) {
                    const auto& Ti = ts[ti];
                    emit(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 1u,
                        WTGT_PARAM, Ti.param_off >> 4, Ti.param_bytes >> 4, 0u));
                    c_wait = WAIT_W;
                }
                emit(make_cmd_compute(
                    c_wait, COP_PE_SP24, act_mode, false, src_pool, dst_pool, wb,
                    false, s2, pad_en, kh_mode, pad_y_dis, false, false, 0u, false, false,
                    oh, ow, ih, iw, ic_blks, src_base, dst_base, 0u,
                    0u, 0u, 0u, src_rstride, dst_rstride, dst_ch_blks, dst_cb_base + ti * 2u
                ));
                if (ti == 0u && mid_din  != nullptr) emit(*mid_din);
                if (ti == 0u && mid_dout != nullptr) emit(*mid_dout);
                if (ti + 1u < nt) {
                    const uint32_t nb = wb ^ 1u;
                    const auto& TN = ts[ti + 1u];
                    emit(make_cmd_load_w(WAIT_W, 0u, 2u,
                        nb ? WTGT_WBUF1 : WTGT_WBUF0, TN.w0_off >> 4, TN.w0_bytes >> 4, 0u,
                        nb ? WTGT_IBUF1 : WTGT_IBUF0, TN.w1_off >> 4, TN.w1_bytes >> 4, 0u));
                }
            }
        } else if (sp) {
            // Compact 2-cmd/tile fused WBUF+IBUF+PARAM (n_subs=3) for tiny 1x1 tiles (< 3 KB)
            for (uint32_t ti = 0u; ti < nt; ++ti) {
                const uint32_t wb = ti & 1u;
                const auto& Ti = ts[ti];
                emit(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 3u,
                    wb ? WTGT_WBUF1 : WTGT_WBUF0, Ti.w0_off >> 4, Ti.w0_bytes >> 4, 0u,
                    wb ? WTGT_IBUF1 : WTGT_IBUF0, Ti.w1_off >> 4, Ti.w1_bytes >> 4, 0u,
                    WTGT_PARAM, Ti.param_off >> 4, Ti.param_bytes >> 4, 0u));
                uint32_t c_wait = (ti == 0u) ? (wm_first | WAIT_W) : WAIT_W;
                emit(make_cmd_compute(
                    c_wait, COP_PE_SP24, act_mode, false, src_pool, dst_pool, wb,
                    false, s2, pad_en, kh_mode, pad_y_dis, false, false, 0u, false, false,
                    oh, ow, ih, iw, ic_blks, src_base, dst_base, 0u,
                    0u, 0u, 0u, src_rstride, dst_rstride, dst_ch_blks, dst_cb_base + ti * 2u
                ));
                if (ti == 0u && mid_din  != nullptr) emit(*mid_din);
                if (ti == 0u && mid_dout != nullptr) emit(*mid_dout);
            }
        } else {
            // Dense layer (sp == 0): uses both WBUF0 & WBUF1 per tile
            for (uint32_t ti = 0u; ti < nt; ++ti) {
                const auto& Ti = ts[ti];
                emit(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 3u,
                    WTGT_WBUF0, Ti.w0_off >> 4, Ti.w0_bytes >> 4, 0u,
                    WTGT_WBUF1, Ti.w1_off >> 4, Ti.w1_bytes >> 4, 0u,
                    WTGT_PARAM, Ti.param_off >> 4, Ti.param_bytes >> 4, 0u));
                uint32_t c_wait = (ti == 0u) ? (wm_first | WAIT_W) : WAIT_W;
                emit(make_cmd_compute(
                    c_wait, COP_PE_DENSE, act_mode, false, src_pool, dst_pool, 0u,
                    false, s2, pad_en, kh_mode, pad_y_dis, eff_dp, false, 0u, false, false,
                    oh, ow, ih, iw, ic_blks, src_base, dst_base, 0u,
                    0u, 0u, 0u, src_rstride, dst_rstride, dst_ch_blks, dst_cb_base + ti * 2u
                ));
                if (ti == 0u && mid_din  != nullptr) emit(*mid_din);
                if (ti == 0u && mid_dout != nullptr) emit(*mid_dout);
            }
        }
    }

    // Helper: Emit a 100-query Linear layer segment (out_i16==0 or out_i16==1, 1 or 2 shared-in outputs!)
    // Input always at BASE1.B1_DEC_IN (7 rows x 16 px = 112 padded tokens);
    // Outputs dumped to BASE3.B3_DEC_OUT_0 (and optionally B3_DEC_OUT_1).
    void compile_dec_linear_seg(int seg_id, int id0, int id1 = -1) {
        begin_seg(seg_id);
        const auto& L0 = layers[id0];
        const uint32_t rows = 7u, ow = 16u;
        const bool is_c4 = (L0.ci <= 8u);
        const uint32_t ch_in = is_c4 ? 1u : (L0.ci / 16u);
        const uint32_t rs_in = ch_in;
        emit(make_cmd_din(WAIT_NONE, 1u, V3Mem::B1_DEC_IN >> 4, 0u, PACK_RAW, false, false, false,
                          ow * ch_in, ow * ch_in, 0u, ow, ch_in, rs_in, ch_in, 0u, rows));

        int ids[2] = {id0, id1};
        uint32_t out_offs[2] = {V3Mem::B3_DEC_OUT_0, V3Mem::B3_DEC_OUT_1};
        int n_outs = (id1 >= 0) ? 2 : 1;

        for (int oi = 0; oi < n_outs; ++oi) {
            const auto& L = layers[ids[oi]];
            const bool sp = (L.is_sparse != 0);
            const bool o16 = (L.out_i16 != 0);
            const uint32_t nt = L.tile_count;
            const HwBenchTileDesc* ts = tiles.data() + L.tile_start;

            if (!o16) {
                uint32_t ch_out = L.co / 16u;
                uint32_t p_out_base = (oi == 0) ? 0u : 2048u;
                emit_conv_i8_all_tiles(
                    ids[oi], (oi == 0) ? WAIT_DIN : WAIT_NONE,
                    0u, 0u, rs_in,
                    1u, p_out_base, ch_out, ch_out, 0u,
                    rows, ow, rows, ow, false, 0u, 0u, !is_c4
                );
                emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 3u, out_offs[oi] >> 4, 1u, false,
                                   ow * ch_out, ow * ch_out, p_out_base, ow, ch_out, ch_out, rows, rows * ow * ch_out));
            } else {
                // out_i16 == 1 (dense): ping-pong Pool 1 [0] / [2048] across tiles to overlap DOUT(ti-1) || PE(ti)!
                const uint32_t ic_blks = is_c4 ? 1u : (L.ci / 8u);
                const bool eff_dp = !is_c4;
                const uint32_t tile_rows = rows * 2u; // 14 URAM rows per tile
                const uint32_t tile_beats = tile_rows * ow * 2u; // 448 beats = 7168 B per tile
                for (uint32_t ti = 0u; ti < nt; ++ti) {
                    const auto& Ti = ts[ti];
                    const uint32_t cur_base = (ti & 1u) ? 2048u : 0u;
                    emit(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 3u,
                        WTGT_WBUF0, Ti.w0_off >> 4, Ti.w0_bytes >> 4, 0u,
                        WTGT_WBUF1, Ti.w1_off >> 4, Ti.w1_bytes >> 4, 0u,
                        WTGT_PARAM, Ti.param_off >> 4, Ti.param_bytes >> 4, 0u));
                    uint32_t c_wm = WAIT_W | ((oi == 0 && ti == 0u) ? WAIT_DIN : 0u) | ((ti >= 2u || (oi > 0 && ti == 0u)) ? WAIT_DOUT : 0u);
                    emit(make_cmd_compute(
                        c_wm, sp ? COP_PE_SP24 : COP_PE_DENSE, 0u, true, 0u, 1u, 0u,
                        false, false, false, 0u, false, eff_dp, false, 0u, false, false,
                        rows, ow, rows, ow, ic_blks, 0u, cur_base, 0u,
                        0u, 0u, 0u, rs_in, 2u, 2u, 0u
                    ));
                    if (ti > 0u) {
                        uint32_t prev_base = ((ti - 1u) & 1u) ? 2048u : 0u;
                        uint32_t prev_off = (out_offs[oi] >> 4) + (ti - 1u) * tile_beats;
                        emit(make_cmd_dout(WAIT_DOUT, 3u, prev_off, 1u, false,
                                           ow * 2u, ow * 2u, prev_base, ow, 2u, 2u, tile_rows, tile_beats));
                    }
                }
                // Drain final tile
                uint32_t last_ti = nt - 1u;
                uint32_t last_base = (last_ti & 1u) ? 2048u : 0u;
                uint32_t last_off = (out_offs[oi] >> 4) + last_ti * tile_beats;
                emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 3u, last_off, 1u, false,
                                   ow * 2u, ow * 2u, last_base, ow, 2u, 2u, tile_rows, tile_beats));
            }
        }
        end_seg(seg_id);
    }

    // Helper: Emit fused on-chip Decoder FFN linear1 (256->1024 ReLU) -> linear2 (1024->256)
    void compile_dec_ffn_seg(int seg_id, int id_l1, int id_l2) {
        begin_seg(seg_id);
        const uint32_t rows = 7u, ow = 16u;
        const auto& L1 = layers[id_l1];
        const auto& L2 = layers[id_l2];
        uint32_t l1_lut = luts.get_lut8_beat(1, L1.out_scale, L2.in_scale);
        emit(make_cmd_din(WAIT_NONE, 1u, V3Mem::B1_DEC_IN >> 4, 0u, PACK_RAW, false, false, false,
                          ow * 16u, ow * 16u, 0u, ow, 16u, 16u, 16u, 0u, rows));
        // linear1: 256 -> 1024 (64 ch_blks, ow=16 -> xg=0 -> 7*64=448 words in Pool 1!)
        emit_conv_i8_all_tiles(id_l1, WAIT_DIN, 0u, 0u, 16u, 1u, 0u, 64u, 64u, 0u,
                               rows, ow, rows, ow, false, 2u, l1_lut);
        // linear2: 1024 -> 256 (Pool 1 -> Pool 0)
        emit_conv_i8_all_tiles(id_l2, WAIT_C, 1u, 0u, 64u, 0u, 0u, 16u, 16u, 0u,
                               rows, ow, rows, ow, false, 0u, 0u);
        emit(make_cmd_dout(WAIT_C, 3u, V3Mem::B3_DEC_OUT_0 >> 4, 0u, false,
                           ow * 16u, ow * 16u, 0u, ow, 16u, 16u, rows, rows * ow * 16u));
        end_seg(seg_id);
    }

    // Helper: Emit whole-frame on-chip CCFM CSP block (conv1, conv2, b0, b1, b2, LUT16, conv3)
    // Expects 512ch concat tensor already in Pool 0[0..], writes 256ch output into Pool 1[0..]
    void emit_csp_onchip_whole(const std::string& pref, uint32_t h, uint32_t w, float conv3_dst_scale) {
        int ic1 = lid(pref + ".conv1.conv");
        int ic2 = lid(pref + ".conv2.conv");
        int ib0 = lid(pref + ".bottlenecks.0.conv");
        int ib1 = lid(pref + ".bottlenecks.1.conv");
        int ib2 = lid(pref + ".bottlenecks.2.conv");
        int ic3 = lid(pref + ".conv3.conv");

        const uint32_t rs512 = uram_row_stride(w, 32u);
        const uint32_t rs128 = uram_row_stride(w, 8u);
        const uint32_t rs256 = uram_row_stride(w, 16u);

        // conv2 (raw INT8, act=0) -> Pool 1[2048..]
        emit_conv_i8_all_tiles(ic2, WAIT_DIN | WAIT_C, 0u, 0u, rs512, 1u, 2048u, rs128, 8u, 0u,
                               h, w, h, w, false, 0u, 0u);
        // conv1 (SiLU -> b0.in) -> Pool 1[0..]
        uint32_t lut_c1 = luts.get_lut8_beat(2, layers[ic1].out_scale, layers[ib0].in_scale);
        emit_conv_i8_all_tiles(ic1, WAIT_C, 0u, 0u, rs512, 1u, 0u, rs128, 8u, 0u,
                               h, w, h, w, false, 2u, lut_c1);
        // b0 (SiLU -> b1.in) -> Pool 0[0..]
        uint32_t lut_b0 = luts.get_lut8_beat(2, layers[ib0].out_scale, layers[ib1].in_scale);
        emit_conv_i8_all_tiles(ib0, WAIT_C, 1u, 0u, rs128, 0u, 0u, rs128, 8u, 0u,
                               h, w, h, w, false, 2u, lut_b0);
        // b1 (SiLU -> b2.in) -> Pool 1[0..]
        uint32_t lut_b1 = luts.get_lut8_beat(2, layers[ib1].out_scale, layers[ib2].in_scale);
        emit_conv_i8_all_tiles(ib1, WAIT_C, 0u, 0u, rs128, 1u, 0u, rs128, 8u, 0u,
                               h, w, h, w, false, 2u, lut_b1);
        // b2 (RAW INT8, act=0) -> Pool 0[0..]
        emit_conv_i8_all_tiles(ib2, WAIT_C, 1u, 0u, rs128, 0u, 0u, rs128, 8u, 0u,
                               h, w, h, w, false, 0u, 0u);
        // COP_VEC_LUT16 (SiLU(b2) + SiLU(conv2) -> conv3.in, relu=0): A=Pool0[0], B=Pool1[2048] -> Pool0[2048]
        uint32_t l16a = luts.get_lut16_beat(2, layers[ib2].out_scale, layers[ic3].in_scale);
        uint32_t l16b = luts.get_lut16_beat(2, layers[ic2].out_scale, layers[ic3].in_scale);
        ensure_lut16(l16a, l16b, WAIT_C | WAIT_W);
        emit(make_cmd_compute(
            WAIT_ALL, COP_VEC_LUT16, 0u, false, 0u, 0u, 0u,
            false, false, false, 0u, false, false, false, 2048u, false, false,
            h, w, h, w, 8u, 0u, 2048u, 0u, 0u, 0u, 0u, rs128, rs128, 8u, 0u
        ));
        // conv3 (SiLU -> conv3_dst_scale): Pool0[2048] -> Pool1[0]
        uint32_t lut_c3 = luts.get_lut8_beat(2, layers[ic3].out_scale, conv3_dst_scale);
        emit_conv_i8_all_tiles(ic3, WAIT_C, 0u, 2048u, rs128, 1u, 0u, rs256, 16u, 0u,
                               h, w, h, w, false, 2u, lut_c3);
    }

    int compile_all() {
        // Verify critical layer names exist
        if (lid("backbone.conv1.conv1_1.conv") < 0 || lid("decoder.dec_score_head.2") < 0) return -300;

        // =====================================================================
        // SEGMENT 0: SEG_BACKBONE_ENCPROJ (RGB -> Stem -> S0..S3 -> enc_proj0/1/2)
        // =====================================================================
        begin_seg(SEG_BACKBONE_ENCPROJ);
        uint32_t bb_s0 = segs[SEG_BACKBONE_ENCPROJ].pc_start;
        {
            // --- 1. Full 4-Stage On-Chip Fused Stem: conv1_1 -> conv1_2 -> conv1_3 -> MaxPool3x3_s2 ---
            // Eliminates 13.11 MB of 320x320 DDR traffic (B2_CONV1_1 & B2_CONV1_2) with 16 strips of oh_mp=10!
            {
                int id_c1 = lid("backbone.conv1.conv1_1.conv");
                int id_c2 = lid("backbone.conv1.conv1_2.conv");
                int id_c3 = lid("backbone.conv1.conv1_3.conv");
                float s0_in = layers[lid("backbone.res_layers.0.blocks.0.branch2a.conv")].in_scale;
                uint32_t lut_c2 = luts.get_lut8_beat(1, layers[id_c2].out_scale, layers[id_c3].in_scale);
                uint32_t lut_c3 = luts.get_lut8_beat(1, layers[id_c3].out_scale, s0_in);
                const uint32_t c1_in_rs  = uram_row_stride(640u, 1u); // 80 (max 51*80 = 4080 <= 4096)
                const uint32_t c1_out_rs = uram_row_stride(320u, 2u); // 40 (max 25*40 = 1000 <= 2048)
                const uint32_t c3_mid_rs = uram_row_stride(320u, 4u); // 80 (max 21*80 = 1680 <= 2048)
                const uint32_t mp_out_rs = uram_row_stride(160u, 4u); // 40 (10*40 = 400 <= 2048)
                const uint32_t mp_oh = 10u;

                for (uint32_t s = 0u; s < 16u; ++s) {
                    const bool slice_first = ((s & 3u) == 0u);
                    uint32_t y0    = s * mp_oh;
                    uint32_t yc3_0 = (y0 == 0u) ? 0u : (2u * y0 - 1u);
                    uint32_t yc3_1 = std::min<uint32_t>(319u, 2u * (y0 + mp_oh - 1u) + 1u);
                    uint32_t oh_c3 = yc3_1 - yc3_0 + 1u;
                    uint32_t yc2_0 = (yc3_0 == 0u) ? 0u : (yc3_0 - 1u);
                    uint32_t yc2_1 = std::min<uint32_t>(319u, yc3_1 + 1u);
                    uint32_t oh_c2 = yc2_1 - yc2_0 + 1u;
                    uint32_t yc1_0 = (yc2_0 == 0u) ? 0u : (yc2_0 - 1u);
                    uint32_t yc1_1 = std::min<uint32_t>(319u, yc2_1 + 1u);
                    uint32_t oh_c1 = yc1_1 - yc1_0 + 1u;
                    uint32_t yi0   = (yc1_0 == 0u) ? 0u : (2u * yc1_0 - 1u);
                    uint32_t yi1   = std::min<uint32_t>(639u, 2u * yc1_1 + 1u);
                    uint32_t ih_rgb = yi1 - yi0 + 1u;

                    // DIN(RGB -> Pool0[0..4079]) overlaps DOUT(s-1) reading Pool1[2048..2447]!
                    emit(make_cmd_din(slice_first ? WAIT_ALL : WAIT_C, 1u, (V3Mem::B1_RGB_IN >> 4) + yi0 * 120u,
                                      0u, PACK_RGB3, false, false, false, 120u, 120u, 0u, 640u, 1u, c1_in_rs, 1u, 0u, ih_rgb));
                    // conv1_1: Pool0[0..4079] -> Pool1[0..999] (overlaps DOUT(s-1) reading Pool1[2048..2447]!)
                    emit_conv_i8_all_tiles(id_c1, WAIT_DIN, 0u, 0u, c1_in_rs, 1u, 0u, c1_out_rs, 2u, 0u,
                                           oh_c1, 320u, ih_rgb, 640u, (yc1_0 > 0u), 1u, 0u, false);
                    // conv1_2: Pool1[0..999] -> Pool0[0..919] (wait DOUT(s-1) so Pool1 Port A is free!)
                    emit_conv_i8_all_tiles(id_c2, WAIT_C | ((!slice_first) ? WAIT_DOUT : 0u), 1u, 0u, c1_out_rs, 0u, 0u, c1_out_rs, 2u, 0u,
                                           oh_c2, 320u, oh_c1, 320u, (yc2_0 > 0u), 2u, lut_c2, true);
                    // conv1_3: Pool0[0..919] -> Pool1[0..1679]
                    emit_conv_i8_all_tiles(id_c3, WAIT_C, 0u, 0u, c1_out_rs, 1u, 0u, c3_mid_rs, 4u, 0u,
                                           oh_c3, 320u, oh_c2, 320u, (yc3_0 > 0u), 2u, lut_c3, true);
                    // MaxPool3x3_s2: Pool1[0..1679] -> Pool1[2048..2447] (non-overlapping same-pool Port A->B!)
                    emit(make_cmd_compute(
                        WAIT_C, COP_VEC_MAXPOOL, 0u, false, 1u, 1u, 0u,
                        false, true, true, 1u, (y0 > 0u), false, false, 0u, false, false,
                        mp_oh, 160u, oh_c3, 320u, 4u, 0u, 2048u, 0u, 0u, 0u, 0u, c3_mid_rs, mp_out_rs, 4u, 0u
                    ));
                    emit(make_cmd_dout(WAIT_C, 2u, (V3Mem::B2_MP0 >> 4) + y0 * 640u,
                                       1u, false, 640u, 640u, 2048u, 160u, 4u, mp_out_rs, mp_oh, mp_oh * 640u));
                    if ((s & 3u) == 3u) {
                        record_yield_point(bb_slices, bb_s0);
                    }
                }
            }

            // --- 2. Backbone ResNet-18 Stages 0, 1, 2 (Q8.7 Dual-Tap RES_DUAL + AVG_I16!) ---
            const uint32_t st_H[3]    = {160u, 80u, 40u};
            const uint32_t st_C[3]    = { 64u, 128u, 256u};
            const uint32_t st_oh[3]   = { 20u, 20u, 20u};
            const uint32_t st_inH[3]  = {160u, 160u, 80u};
            const uint32_t st_inC[3]  = { 64u, 64u, 128u};

            for (int st = 0; st < 3; ++st) {
                const std::string p = "backbone.res_layers." + std::to_string(st) + ".blocks";
                int id_sh = lid(p + (st == 0 ? ".0.short.conv" : ".0.short.conv.conv"));
                int id_0a = lid(p + ".0.branch2a.conv");
                int id_0b = lid(p + ".0.branch2b.conv");
                int id_1a = lid(p + ".1.branch2a.conv");
                int id_1b = lid(p + ".1.branch2b.conv");
                int id_next = lid("backbone.res_layers." + std::to_string(st + 1) + ".blocks.0.branch2a.conv");
                int id_avg  = lid("backbone.res_layers." + std::to_string(st + 1) + ".blocks.0.short.conv.conv");

                const uint32_t H = st_H[st], C = st_C[st], oh = st_oh[st];
                const uint32_t inH = st_inH[st], inC = st_inC[st];
                const uint32_t cb_in  = inC / 16u;
                const uint32_t cb_out = C / 16u;
                const uint32_t cb_i16 = cb_out << 1;
                const uint32_t rs_in_0a = uram_row_stride(inH, cb_in);
                const uint32_t rs_in_sh = uram_row_stride(H, cb_in);
                const uint32_t rs_i8    = uram_row_stride(H, cb_out);
                const uint32_t rs_i16   = uram_row_stride(H, cb_i16);
                const uint32_t rs_avg   = uram_row_stride(H >> 1, cb_out);
                const uint32_t in0a_row_beats = inH * cb_in;
                const uint32_t insh_row_beats = H * cb_in;
                const uint32_t out8_row_beats = H * cb_out;
                const uint32_t out16_row_beats = H * cb_i16;
                const uint32_t avg_row_beats  = (H >> 1) * cb_out;
                const uint32_t b2_in_0a = (st == 0) ? V3Mem::B2_MP0 : V3Mem::B2_STAGE_NEXT;
                const uint32_t b2_in_sh = (st == 0) ? V3Mem::B2_MP0 : V3Mem::B2_STAGE_AVG;
                const uint32_t n_strips = H / oh;

                uint32_t lut_0a = luts.get_lut8_beat(1, layers[id_0a].out_scale, layers[id_0b].in_scale);
                uint32_t lut_1a = luts.get_lut8_beat(1, layers[id_1a].out_scale, layers[id_1b].in_scale);
                uint32_t m0a = 0u, m0b = 0u, sh0 = 0u;
                calc_dual_m_sh(static_cast<double>(layers[id_0b].out_scale) / layers[id_1a].in_scale,
                               static_cast<double>(layers[id_sh].out_scale) / layers[id_1a].in_scale,
                               m0a, m0b, sh0);
                uint32_t m1a = 0u, m1b = 0u, sh1 = 0u;
                calc_dual_m_sh(static_cast<double>(layers[id_1b].out_scale) / layers[id_next].in_scale,
                               static_cast<double>(layers[id_1a].in_scale)  / layers[id_next].in_scale,
                               m1a, m1b, sh1);
                uint32_t ma_avg = 0u, sh_avg = 0u;
                calc_avg_i16_m_sh(layers[id_next].in_scale, layers[id_avg].in_scale, ma_avg, sh_avg);

                // Pass 1: blk0 (n_strips) — disjoint Pool1 layout (blk0_q=[0..959], 0a=[1024..2031], short=[2080..3039])
                // Overlaps DOUT(res0_i16)||DIN(in_0a), DOUT(blk0_q)||0a, DIN(in_sh)||0a; yields mid-stage on S0/S1 (~2ms slices)!
                const uint32_t split_half = (st <= 1) ? (n_strips >> 1) : 0u;
                for (uint32_t si = 0u; si < n_strips; ++si) {
                    const bool slice_first = (si == 0u || (split_half > 0u && si == split_half));
                    const bool slice_last  = (si + 1u == n_strips || (split_half > 0u && si + 1u == split_half));
                    uint32_t y0  = si * oh;
                    uint32_t ya0 = (y0 == 0u) ? 0u : (y0 - 1u);
                    uint32_t ya1 = std::min<uint32_t>(H - 1u, y0 + oh);
                    uint32_t oh_a = ya1 - ya0 + 1u;
                    uint32_t yi0 = (st == 0) ? ((ya0 == 0u) ? 0u : (ya0 - 1u))
                                             : ((ya0 == 0u) ? 0u : (2u * ya0 - 1u));
                    uint32_t yi1 = (st == 0) ? std::min<uint32_t>(inH - 1u, ya1 + 1u)
                                             : std::min<uint32_t>(inH - 1u, 2u * ya1 + 1u);
                    uint32_t ih_a = yi1 - yi0 + 1u;
                    // DIN(in_0a -> Pool0[0..1799]) runs concurrently with prev strip's DOUT(res0_i16 reading Pool0[2048..3967])!
                    emit(make_cmd_din(slice_first ? WAIT_ALL : WAIT_C, 2u, (b2_in_0a >> 4) + yi0 * in0a_row_beats,
                                      0u, PACK_RAW, false, false, false, in0a_row_beats, in0a_row_beats,
                                      0u, inH, cb_in, rs_in_0a, cb_in, 0u, ih_a));
                    // Right after 0a tile 0 launches:
                    //   - DIN(in_sh -> Pool0[2048..]) overlaps 0a (DOUT(res0_i16) already done before 0a!)
                    //   - For !slice_first: DOUT(prev blk0_q from Pool1[0..959]) overlaps 0a writing Pool1[1024..2031]!
                    V3Cmd256 din_sh = make_cmd_din(WAIT_DIN, 2u, (b2_in_sh >> 4) + y0 * insh_row_beats,
                                                   0u, PACK_RAW, false, false, false, insh_row_beats, insh_row_beats,
                                                   2048u, H, cb_in, rs_in_sh, cb_in, 0u, oh);
                    V3Cmd256 dout_prev_q{};
                    const V3Cmd256* p_dout_q = nullptr;
                    if (!slice_first) {
                        dout_prev_q = make_cmd_dout(WAIT_DOUT, 2u, (V3Mem::B2_BLK0_Q >> 4) + (y0 - oh) * out8_row_beats,
                                                    1u, false, out8_row_beats, out8_row_beats, 0u, H, cb_out, rs_i8, oh, oh * out8_row_beats);
                        p_dout_q = &dout_prev_q;
                    }
                    emit_conv_i8_all_tiles(id_0a, WAIT_DIN | ((!slice_first) ? WAIT_DOUT : 0u), 0u, 0u, rs_in_0a, 1u, 1024u, rs_i8, cb_out, 0u,
                                           oh_a, H, ih_a, inH, (ya0 > 0u), 2u, lut_0a, true, &din_sh, p_dout_q);
                    // short -> Pool 1[2080..3039] (reads Pool0[2048..], waits DIN(in_sh) which already finished during 0a!)
                    emit_conv_i8_all_tiles(id_sh, WAIT_DIN | WAIT_C, 0u, 2048u, rs_in_sh, 1u, 2080u, rs_i8, cb_out, 0u,
                                           oh, H, oh, H, false, 0u, 0u);
                    // 0b reads Pool 1[1024..2031] -> Pool 0[0..959] (waits prev blk0_q DOUT, already finished during 0a!)
                    emit_conv_i8_all_tiles(id_0b, WAIT_C | ((!slice_first) ? WAIT_DOUT : 0u), 1u, 1024u, rs_i8, 0u, 0u, rs_i8, cb_out, 0u,
                                           oh, H, oh_a, H, (y0 > 0u), 0u, 0u);
                    // COP_VEC_RES_DUAL(sub_op=0, relu=1, en_wr_i16=1, en_wr_i8=1)
                    // A=Pool0[0], B=Pool1[2080] -> i16=Pool0[2048], i8=Pool1[0]
                    emit(make_cmd_compute(
                        WAIT_C, COP_VEC_RES_DUAL, 0u, false, 0u, 0u, 0u,
                        false, false, false, 0u, false, false, true, 2080u, true, true,
                        oh, H, oh, H, cb_out, 0u, 2048u, 0u, m0a, m0b, sh0, rs_i8, rs_i16, 0u, 0u, 0u
                    ));
                    // Emit ONLY DOUT(res0_i16) now; DOUT(blk0_q) launches lazily during next strip's 0a (or drains at slice_last)!
                    emit(make_cmd_dout(WAIT_C, 2u, (V3Mem::B2_RES0_I16 >> 4) + y0 * out16_row_beats,
                                       0u, false, out16_row_beats, out16_row_beats, 2048u, H, cb_i16, rs_i16, oh, oh * out16_row_beats));
                    if (slice_last) {
                        emit(make_cmd_dout(WAIT_DOUT, 2u, (V3Mem::B2_BLK0_Q >> 4) + y0 * out8_row_beats,
                                           1u, false, out8_row_beats, out8_row_beats, 0u, H, cb_out, rs_i8, oh, oh * out8_row_beats));
                        record_yield_point(bb_slices, bb_s0);
                    }
                }

                // Pass 2: blk1 (n_strips) — disjoint Pool1 layout (stage_next=[0..959], 1a=[1024..2031], stage_avg/res0_i16=[2048..3967])
                // Pre-loads blk0_q(si+1) during AVG_I16, runs 1a concurrently with DOUT(stage_next+stage_avg), hides 100% of res0_i16 behind 1b!
                for (uint32_t si = 0u; si < n_strips; ++si) {
                    const bool slice_first = (si == 0u || (split_half > 0u && si == split_half));
                    const bool slice_last  = (si + 1u == n_strips || (split_half > 0u && si + 1u == split_half));
                    uint32_t y0  = si * oh;
                    uint32_t ya0 = (y0 == 0u) ? 0u : (y0 - 1u);
                    uint32_t ya1 = std::min<uint32_t>(H - 1u, y0 + oh);
                    uint32_t oh_a = ya1 - ya0 + 1u;
                    uint32_t yi0 = (ya0 == 0u) ? 0u : (ya0 - 1u);
                    uint32_t yi1 = std::min<uint32_t>(H - 1u, ya1 + 1u);
                    uint32_t ih_a = yi1 - yi0 + 1u;
                    if (slice_first) {
                        emit(make_cmd_din(WAIT_ALL, 2u, (V3Mem::B2_BLK0_Q >> 4) + yi0 * out8_row_beats,
                                          0u, PACK_RAW, false, false, false, out8_row_beats, out8_row_beats,
                                          0u, H, cb_out, rs_i8, cb_out, 0u, ih_a));
                    }
                    // 1a writes Pool1[1024..2031], completely disjoint from DOUT(stage_next Pool1[0..959]) & DOUT(stage_avg Pool1[2048..])!
                    emit_conv_i8_all_tiles(id_1a, WAIT_DIN | WAIT_C, 0u, 0u, rs_i8, 1u, 1024u, rs_i8, cb_out, 0u,
                                           oh_a, H, ih_a, H, (ya0 > 0u), 2u, lut_1a);
                    // 1b reads Pool1[1024..2031] -> writes Pool0[0..959]; launch DIN(res0_i16 -> Pool1[2048..]) right after tile 0!
                    // 1b waits prev DOUT (already finished during 1a!) so Pool1[2048..] is guaranteed free for DIN(res0_i16).
                    V3Cmd256 din_res0 = make_cmd_din(WAIT_DIN, 2u,
                                                     (V3Mem::B2_RES0_I16 >> 4) + y0 * out16_row_beats,
                                                     1u, PACK_RAW, false, false, false, out16_row_beats, out16_row_beats,
                                                     2048u, H, cb_i16, rs_i16, cb_i16, 0u, oh);
                    emit_conv_i8_all_tiles(id_1b, WAIT_C | ((!slice_first) ? WAIT_DOUT : 0u), 1u, 1024u, rs_i8, 0u, 0u, rs_i8, cb_out, 0u,
                                           oh, H, oh_a, H, (y0 > 0u), 0u, 0u, true, &din_res0);
                    // COP_VEC_RES_DUAL(sub_op=1, relu=1, en_wr_i16=1, en_wr_i8=1)
                    // A=1b in Pool0[0], B=res0_i16 in Pool1[2048] -> res1_i16=Pool0[2048], stage_next=Pool1[0]
                    emit(make_cmd_compute(
                        WAIT_C | WAIT_DIN, COP_VEC_RES_DUAL, 0u, false, 0u, 0u, 0u,
                        true, false, false, 0u, false, false, true, 2048u, true, true,
                        oh, H, oh, H, cb_out, 0u, 2048u, 0u, m1a, m1b, sh1, rs_i8, rs_i16, 0u, 0u, 0u
                    ));
                    emit(make_cmd_dout(WAIT_C, 2u, (V3Mem::B2_STAGE_NEXT >> 4) + y0 * out8_row_beats,
                                       1u, false, out8_row_beats, out8_row_beats, 0u, H, cb_out, rs_i8, oh, oh * out8_row_beats));
                    // Overlap next strip's DIN(blk0_q -> Pool0[0..1055]) with AVG_I16 (reads Pool0[2048..3967]) & DOUT(stage_next)!
                    if (!slice_last) {
                        uint32_t ny0  = (si + 1u) * oh;
                        uint32_t nya0 = ny0 - 1u;
                        uint32_t nya1 = std::min<uint32_t>(H - 1u, ny0 + oh);
                        uint32_t nyi0 = (nya0 == 0u) ? 0u : (nya0 - 1u);
                        uint32_t nyi1 = std::min<uint32_t>(H - 1u, nya1 + 1u);
                        uint32_t nih_a = nyi1 - nyi0 + 1u;
                        emit(make_cmd_din(WAIT_C, 2u, (V3Mem::B2_BLK0_Q >> 4) + nyi0 * out8_row_beats,
                                          0u, PACK_RAW, false, false, false, out8_row_beats, out8_row_beats,
                                          0u, H, cb_out, rs_i8, cb_out, 0u, nih_a));
                    }
                    // COP_VEC_AVG_I16: Pool0[2048] -> Pool1[2048] (concurrent with DOUT(stage_next Pool1[0..959]) & DIN(blk0_q Pool0[0..])!)
                    emit(make_cmd_compute(
                        WAIT_C, COP_VEC_AVG_I16, 0u, false, 0u, 1u, 0u,
                        false, true, false, 0u, false, false, true, 0u, false, false,
                        oh >> 1, H >> 1, oh, H, cb_out, 2048u, 2048u, 0u, ma_avg, 0u, sh_avg, rs_i16, rs_avg, cb_out, 0u
                    ));
                    emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 2u, (V3Mem::B2_STAGE_AVG >> 4) + (y0 >> 1) * avg_row_beats,
                                       1u, false, avg_row_beats, avg_row_beats, 2048u, H >> 1, cb_out, rs_avg, oh >> 1, (oh >> 1) * avg_row_beats));
                    if (slice_last) {
                        record_yield_point(bb_slices, bb_s0);
                    }
                }

                // Right after S1 finishes: run encoder.input_proj.0 (80x80, 128->256, 4 strips oh=20, full Pool0+Pool1 ping-pong!) -> BASE1.B1_P3_IN
                if (st == 1) {
                    int id_ep0 = lid("encoder.input_proj.0.conv");
                    float dst_s = layers[lid("encoder.fpn_blocks.1.conv1.conv")].in_scale;
                    uint32_t lut_ep0 = luts.get_lut8_beat(0, layers[id_ep0].out_scale, dst_s);
                    const uint32_t rs_p3 = uram_row_stride(80u, 16u); // 80 (20*80=1600 <= 2048!)
                    emit(make_cmd_din(WAIT_ALL, 2u, V3Mem::B2_STAGE_NEXT >> 4,
                                      0u, PACK_RAW, false, false, false, 640u, 640u, 0u, 80u, 8u, rs_i8, 8u, 0u, 20u));
                    for (uint32_t si = 0u; si < 4u; ++si) {
                        uint32_t y0 = si * 20u;
                        uint32_t p0_cur = (si & 1u) ? 2048u : 0u;
                        uint32_t p1_cur = (si & 1u) ? 2048u : 0u;
                        V3Cmd256 din_nxt{};
                        const V3Cmd256* p_din_nxt = nullptr;
                        if (si + 1u < 4u) {
                            din_nxt = make_cmd_din(WAIT_DIN, 2u, (V3Mem::B2_STAGE_NEXT >> 4) + (y0 + 20u) * 640u,
                                                   0u, PACK_RAW, false, false, false, 640u, 640u, p0_cur ^ 2048u, 80u, 8u, rs_i8, 8u, 0u, 20u);
                            p_din_nxt = &din_nxt;
                        }
                        emit_conv_i8_all_tiles(id_ep0, WAIT_DIN | ((si > 0u) ? WAIT_C : 0u), 0u, p0_cur, rs_i8, 1u, p1_cur, rs_p3, 16u, 0u,
                                               20u, 80u, 20u, 80u, false, 2u, lut_ep0, true, p_din_nxt);
                        emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 1u, (V3Mem::B1_P3_IN >> 4) + y0 * 1280u,
                                           1u, false, 1280u, 1280u, p1_cur, 80u, 16u, rs_p3, 20u, 20u * 1280u));
                    }
                    record_yield_point(bb_slices, bb_s0);
                }
                // Right after S2 finishes: run encoder.input_proj.1 (40x40, 256->256) -> BASE1.B1_P4_IN!
                if (st == 2) {
                    int id_ep1 = lid("encoder.input_proj.1.conv");
                    float dst_s = layers[lid("encoder.fpn_blocks.0.conv1.conv")].in_scale;
                    uint32_t lut_ep1 = luts.get_lut8_beat(0, layers[id_ep1].out_scale, dst_s);
                    emit(make_cmd_din(WAIT_ALL, 2u, V3Mem::B2_STAGE_NEXT >> 4,
                                      0u, PACK_RAW, false, false, false, 640u, 640u, 0u, 40u, 16u, rs_i8, 16u, 0u, 40u));
                    emit_conv_i8_all_tiles(id_ep1, WAIT_DIN, 0u, 0u, rs_i8, 1u, 0u, rs_i8, 16u, 0u,
                                           40u, 40u, 40u, 40u, false, 2u, lut_ep1);
                    emit(make_cmd_dout(WAIT_C, 1u, V3Mem::B1_P4_IN >> 4,
                                       1u, false, 640u, 640u, 0u, 40u, 16u, rs_i8, 40u, 40u * 640u));
                    record_yield_point(bb_slices, bb_s0);
                }
            }

            // --- 3. Backbone Stage 3 (20x20x512, whole-frame on-chip + COP_VEC_LUT16(relu=1)) + encoder.input_proj.2 ---
            {
                const std::string p = "backbone.res_layers.3.blocks";
                int id_sh = lid(p + ".0.short.conv.conv");
                int id_0a = lid(p + ".0.branch2a.conv");
                int id_0b = lid(p + ".0.branch2b.conv");
                int id_1a = lid(p + ".1.branch2a.conv");
                int id_1b = lid(p + ".1.branch2b.conv");
                int id_ep2 = lid("encoder.input_proj.2.conv");

                const uint32_t rs_s2   = uram_row_stride(40u, 16u); // 48 -> 40*48=1920
                const uint32_t rs_avg2 = uram_row_stride(20u, 16u); // 32 -> 20*32=640
                const uint32_t rs_s3   = uram_row_stride(20u, 32u); // 64 -> 20*64=1280

                // Load S2 (40x40x256) -> Pool0[0..1919] and avg_S2 (20x20x256) -> Pool0[2048..2687]
                emit(make_cmd_din(WAIT_ALL, 2u, V3Mem::B2_STAGE_NEXT >> 4, 0u, PACK_RAW, false, false, false,
                                  640u, 640u, 0u, 40u, 16u, rs_s2, 16u, 0u, 40u));
                emit(make_cmd_din(WAIT_DIN, 2u, V3Mem::B2_STAGE_AVG >> 4, 0u, PACK_RAW, false, false, false,
                                  320u, 320u, 2048u, 20u, 16u, rs_avg2, 16u, 0u, 20u));
                // short -> Pool1[2048], 0a -> Pool1[0], 0b -> Pool0[0]
                emit_conv_i8_all_tiles(id_sh, WAIT_DIN, 0u, 2048u, rs_avg2, 1u, 2048u, rs_s3, 32u, 0u, 20u, 20u, 20u, 20u, false, 0u, 0u);
                uint32_t lut_0a = luts.get_lut8_beat(1, layers[id_0a].out_scale, layers[id_0b].in_scale);
                emit_conv_i8_all_tiles(id_0a, WAIT_C, 0u, 0u, rs_s2, 1u, 0u, rs_s3, 32u, 0u, 20u, 20u, 40u, 40u, false, 2u, lut_0a);
                emit_conv_i8_all_tiles(id_0b, WAIT_C, 1u, 0u, rs_s3, 0u, 0u, rs_s3, 32u, 0u, 20u, 20u, 20u, 20u, false, 0u, 0u);
                // S3 blk0 COP_VEC_RES_DUAL(sub_op=0, relu=1, en_wr_i16=0, en_wr_i8=1):
                // A=Pool0[0..1279], B=Pool1[2048..3327] -> i8=Pool0[2048..3327] (dst_pool=1 => ~dst_pool=0!)
                uint32_t s3_m0a = 0u, s3_m0b = 0u, s3_sh0 = 0u;
                calc_dual_m_sh(static_cast<double>(layers[id_0b].out_scale) / layers[id_1a].in_scale,
                               static_cast<double>(layers[id_sh].out_scale) / layers[id_1a].in_scale,
                               s3_m0a, s3_m0b, s3_sh0);
                emit(make_cmd_compute(
                    WAIT_ALL, COP_VEC_RES_DUAL, 0u, false, 0u, 1u, 0u,
                    false, false, false, 0u, false, false, true, 2048u, false, true,
                    20u, 20u, 20u, 20u, 32u, 0u, 0u, 0u, s3_m0a, s3_m0b, s3_sh0, rs_s3, rs_s3, 0u, 0u, 2048u
                ));
                // Dump blk0_q (200 KB) to BASE2.B2_BLK0_Q for opposite-pool parity before blk1 RES_DUAL
                emit(make_cmd_dout(WAIT_C, 2u, V3Mem::B2_BLK0_Q >> 4, 0u, false, 640u, 640u, 2048u, 20u, 32u, rs_s3, 20u, 20u * 640u));
                // 1a (Pool0[2048] -> Pool1[0]), 1b (Pool1[0] -> Pool0[0]) + mid_din reloads blk0_q into Pool1[2048]!
                uint32_t lut_1a = luts.get_lut8_beat(1, layers[id_1a].out_scale, layers[id_1b].in_scale);
                emit_conv_i8_all_tiles(id_1a, WAIT_DOUT, 0u, 2048u, rs_s3, 1u, 0u, rs_s3, 32u, 0u, 20u, 20u, 20u, 20u, false, 2u, lut_1a);
                V3Cmd256 din_s3_q = make_cmd_din(WAIT_DIN, 2u, V3Mem::B2_BLK0_Q >> 4, 1u, PACK_RAW, false, false, false,
                                                 640u, 640u, 2048u, 20u, 32u, rs_s3, 32u, 0u, 20u);
                emit_conv_i8_all_tiles(id_1b, WAIT_C, 1u, 0u, rs_s3, 0u, 0u, rs_s3, 32u, 0u, 20u, 20u, 20u, 20u, false, 0u, 0u, true, &din_s3_q);
                // S3 blk1 COP_VEC_RES_DUAL(sub_op=0, relu=1, en_wr_i16=0, en_wr_i8=1):
                // A=Pool0[0..1279], B=Pool1[2048..3327] -> i8=Pool0[2048..3327]
                uint32_t s3_m1a = 0u, s3_m1b = 0u, s3_sh1 = 0u;
                calc_dual_m_sh(static_cast<double>(layers[id_1b].out_scale) / layers[id_ep2].in_scale,
                               static_cast<double>(layers[id_1a].in_scale)  / layers[id_ep2].in_scale,
                               s3_m1a, s3_m1b, s3_sh1);
                emit(make_cmd_compute(
                    WAIT_C | WAIT_DIN, COP_VEC_RES_DUAL, 0u, false, 0u, 1u, 0u,
                    false, false, false, 0u, false, false, true, 2048u, false, true,
                    20u, 20u, 20u, 20u, 32u, 0u, 0u, 0u, s3_m1a, s3_m1b, s3_sh1, rs_s3, rs_s3, 0u, 0u, 2048u
                ));
                // encoder.input_proj.2 (20x20, 512->256, act=0): Pool0[2048] -> Pool1[0] -> BASE1.B1_P5_IN
                emit_conv_i8_all_tiles(id_ep2, WAIT_C, 0u, 2048u, rs_s3, 1u, 0u, rs_avg2, 16u, 0u,
                                       20u, 20u, 20u, 20u, false, 0u, 0u);
                emit(make_cmd_dout(WAIT_C, 1u, V3Mem::B1_P5_IN >> 4, 1u, false, 320u, 320u, 0u, 20u, 16u, rs_avg2, 20u, 20u * 320u));
            }
        }
        end_seg(SEG_BACKBONE_ENCPROJ);
        bb_slices.push_back({bb_s0, segs[SEG_BACKBONE_ENCPROJ].pc_end, true});

        // =====================================================================
        // SEGMENTS 1..6: LFM 2 Blocks (6 Mini-Segments, 400 tokens as 25x16!)
        // =====================================================================
        for (int bi = 0; bi < 2; ++bi) {
            const std::string p = "encoder.encoder.0.blocks." + std::to_string(bi);
            int s_in  = (bi == 0) ? SEG_LFM0_INPROJ  : SEG_LFM1_INPROJ;
            int s_out = (bi == 0) ? SEG_LFM0_OUTPROJ : SEG_LFM1_OUTPROJ;
            int s_ffn = (bi == 0) ? SEG_LFM0_FFN     : SEG_LFM1_FFN;

            // in_proj: 25x16 (400 tokens), 256 -> 768 (48 ch_blks; ow=16 so xg=0 -> ZERO collision!)
            begin_seg(s_in);
            emit(make_cmd_din(WAIT_NONE, 1u, V3Mem::B1_LFM_IN >> 4, 0u, PACK_RAW, false, false, false,
                              256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, 25u));
            emit_conv_i8_all_tiles(lid(p + ".in_proj.0"), WAIT_DIN, 0u, 0u, 16u, 1u, 0u, 48u, 48u, 0u,
                                   25u, 16u, 25u, 16u, false, 0u, 0u);
            emit(make_cmd_dout(WAIT_C, 3u, V3Mem::B3_LFM_OUT >> 4, 1u, false,
                               768u, 768u, 0u, 16u, 48u, 48u, 25u, 25u * 768u));
            end_seg(s_in);

            // out_proj: 25x16, 256 -> 256
            begin_seg(s_out);
            emit(make_cmd_din(WAIT_NONE, 1u, V3Mem::B1_LFM_IN >> 4, 0u, PACK_RAW, false, false, false,
                              256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, 25u));
            emit_conv_i8_all_tiles(lid(p + ".out_proj.0"), WAIT_DIN, 0u, 0u, 16u, 1u, 0u, 16u, 16u, 0u,
                                   25u, 16u, 25u, 16u, false, 0u, 0u);
            emit(make_cmd_dout(WAIT_C, 3u, V3Mem::B3_LFM_OUT >> 4, 1u, false,
                               256u, 256u, 0u, 16u, 16u, 16u, 25u, 25u * 256u));
            end_seg(s_out);

            // Fused ffn.0 (256->512 ReLU) -> ffn.3 (512->256)
            begin_seg(s_ffn);
            int id_f0 = lid(p + ".ffn.0"), id_f3 = lid(p + ".ffn.3");
            uint32_t lut_f0 = luts.get_lut8_beat(1, layers[id_f0].out_scale, layers[id_f3].in_scale);
            emit(make_cmd_din(WAIT_NONE, 1u, V3Mem::B1_LFM_IN >> 4, 0u, PACK_RAW, false, false, false,
                              256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, 25u));
            emit_conv_i8_all_tiles(id_f0, WAIT_DIN, 0u, 0u, 16u, 1u, 0u, 32u, 32u, 0u,
                                   25u, 16u, 25u, 16u, false, 2u, lut_f0);
            emit_conv_i8_all_tiles(id_f3, WAIT_C, 1u, 0u, 32u, 0u, 0u, 16u, 16u, 0u,
                                   25u, 16u, 25u, 16u, false, 0u, 0u);
            emit(make_cmd_dout(WAIT_C, 3u, V3Mem::B3_LFM_OUT >> 4, 0u, false,
                               256u, 256u, 0u, 16u, 16u, 16u, 25u, 25u * 256u));
            end_seg(s_ffn);
        }

        // =====================================================================
        // SEGMENT 7: SEG_CCFM_ENC_VALPROJ (ENTIRE CCFM + dec.input_proj + 3x value_proj + enc_output.proj!)
        // =====================================================================
        begin_seg(SEG_CCFM_ENC_VALPROJ);
        uint32_t cc_s0 = segs[SEG_CCFM_ENC_VALPROJ].pc_start;
        {
            const uint32_t rs20_256 = uram_row_stride(20u, 16u); // 32
            const uint32_t rs20_512 = uram_row_stride(20u, 32u); // 64
            const uint32_t rs40_256 = uram_row_stride(40u, 16u); // 48
            const uint32_t rs40_512 = uram_row_stride(40u, 32u); // 96
            const uint32_t rs80_128 = uram_row_stride(80u, 8u);  // 40
            const uint32_t rs80_256 = uram_row_stride(80u, 16u); // 80
            const uint32_t rs80_512 = uram_row_stride(80u, 32u); // 160

            // A. lateral_convs.0 (20x20, 256->256, RAW INT8 -> B2_LAT0)
            int id_lat0 = lid("encoder.lateral_convs.0.conv");
            emit(make_cmd_din(WAIT_NONE, 1u, V3Mem::B1_LFM_IN >> 4, 0u, PACK_RAW, false, false, false,
                              320u, 320u, 0u, 20u, 16u, rs20_256, 16u, 0u, 20u));
            emit_conv_i8_all_tiles(id_lat0, WAIT_DIN, 0u, 0u, rs20_256, 1u, 0u, rs20_256, 16u, 0u,
                                   20u, 20u, 20u, 20u, false, 0u, 0u);
            emit(make_cmd_dout(WAIT_C, 2u, V3Mem::B2_LAT0 >> 4, 1u, false,
                               320u, 320u, 0u, 20u, 16u, rs20_256, 20u, 20u * 320u));

            // B. Up2x(lat0 + DIN_LUT SiLU) + Concat(p4_in) -> fpn_blocks.0 (whole 40x40 on-chip) -> lateral_convs.1 -> B2_LAT1!
            int id_lat1 = lid("encoder.lateral_convs.1.conv");
            float s_fpn0_in = layers[lid("encoder.fpn_blocks.0.conv1.conv")].in_scale;
            uint32_t din_lut_lat0_fpn0 = luts.get_lut8_beat(2, layers[id_lat0].out_scale, s_fpn0_in);
            ensure_din_lut(din_lut_lat0_fpn0, WAIT_ALL);
            emit(make_cmd_din(WAIT_W, 2u, V3Mem::B2_LAT0 >> 4, 0u, PACK_RAW, true, true, false,
                              320u, 320u, 0u, 20u, 16u, rs40_512, 32u, 0u, 20u));
            emit(make_cmd_din(WAIT_DIN, 1u, V3Mem::B1_P4_IN >> 4, 0u, PACK_RAW, false, false, false,
                              640u, 640u, 0u, 40u, 16u, rs40_512, 32u, 16u, 40u));
            emit_csp_onchip_whole("encoder.fpn_blocks.0", 40u, 40u, layers[id_lat1].in_scale);
            // lateral_convs.1 directly from Pool 1[0..1919] -> Pool 0[0..1919] -> B2_LAT1!
            uint32_t lut_lat1 = luts.get_lut8_beat(2, layers[id_lat1].out_scale, layers[id_lat1].out_scale);
            emit_conv_i8_all_tiles(id_lat1, WAIT_C, 1u, 0u, rs40_256, 0u, 0u, rs40_256, 16u, 0u,
                                   40u, 40u, 40u, 40u, false, 2u, lut_lat1);
            emit(make_cmd_dout(WAIT_C, 2u, V3Mem::B2_LAT1 >> 4, 0u, false,
                               640u, 640u, 0u, 40u, 16u, rs40_256, 40u, 40u * 640u));
            record_yield_point(ccfm_slices, cc_s0);

            // C. fpn_blocks.1 (80x80):
            //   Pass 1 (7 strips oh={12..12,8}, ALL y0=0 mod 4 for exact 16-bank XOR parity!):
            //     full Pool0[0/2048] DIN||PE + Pool1[0..3199] zero-DDR ic1 + Pool1[3200..3679] DOUT||ic1!
            //   Pass 2: whole-frame 80x80x128 b0->b1->b2 in Pool0[0..3199] + pre-loads C2[0..19] during b2!
            //   Pass 3 (4 strips oh=20, ALL y0=0 mod 4): ZERO-DDR b2 stays resident in Pool0[0..3199], LUT16->Pool0[3200..3999], ic3->Pool1[0/1600]!
            {
                const std::string pf = "encoder.fpn_blocks.1";
                int ic1 = lid(pf + ".conv1.conv"), ic2 = lid(pf + ".conv2.conv");
                int ib0 = lid(pf + ".bottlenecks.0.conv"), ib1 = lid(pf + ".bottlenecks.1.conv"), ib2 = lid(pf + ".bottlenecks.2.conv");
                int ic3 = lid(pf + ".conv3.conv");
                int id_ds0 = lid("encoder.downsample_convs.0.conv");
                uint32_t lut_c1 = luts.get_lut8_beat(2, layers[ic1].out_scale, layers[ib0].in_scale);

                const uint32_t p1_oh[7] = {12u, 12u, 12u, 12u, 12u, 12u, 8u};
                // Pre-load strip 0 (y0=0, 12 rows -> 1920 words in Pool0[0..1919])
                emit(make_cmd_din(WAIT_ALL, 2u, V3Mem::B2_LAT1 >> 4,
                                  0u, PACK_RAW, false, true, false, 640u, 640u, 0u, 40u, 16u, rs80_512, 32u, 0u, p1_oh[0] >> 1));
                emit(make_cmd_din(WAIT_DIN, 1u, V3Mem::B1_P3_IN >> 4,
                                  0u, PACK_RAW, false, false, false, 1280u, 1280u, 0u, 80u, 16u, rs80_512, 32u, 16u, p1_oh[0]));
                uint32_t y0 = 0u;
                for (uint32_t si = 0u; si < 7u; ++si) {
                    uint32_t oh_s = p1_oh[si];
                    uint32_t p0_cur = (si & 1u) ? 2048u : 0u;
                    uint32_t p0_nxt = p0_cur ^ 2048u;
                    V3Cmd256 din_lat{}, din_p3{};
                    const V3Cmd256 *p_din_lat = nullptr, *p_din_p3 = nullptr;
                    if (si + 1u < 7u) {
                        uint32_t ny0  = y0 + oh_s;
                        uint32_t noh  = p1_oh[si + 1u];
                        din_lat = make_cmd_din(WAIT_DIN, 2u, (V3Mem::B2_LAT1 >> 4) + (ny0 >> 1) * 640u,
                                               0u, PACK_RAW, false, true, false, 640u, 640u, p0_nxt, 40u, 16u, rs80_512, 32u, 0u, noh >> 1);
                        din_p3  = make_cmd_din(WAIT_DIN, 1u, (V3Mem::B1_P3_IN >> 4) + ny0 * 1280u,
                                               0u, PACK_RAW, false, false, false, 1280u, 1280u, p0_nxt, 80u, 16u, rs80_512, 32u, 16u, noh);
                        p_din_lat = &din_lat;
                        p_din_p3  = &din_p3;
                    }
                    // ic1 -> Pool1[y0*40..(y0+oh_s)*40-1], overlapping DIN(lat1 of si+1) & DOUT(ic2 of si-1 reading Pool1[3200..3679])!
                    emit_conv_i8_all_tiles(ic1, WAIT_DIN | ((si > 0u) ? WAIT_C : 0u), 0u, p0_cur, rs80_512, 1u, y0 * rs80_128, rs80_128, 8u, 0u,
                                           oh_s, 80u, oh_s, 80u, false, 2u, lut_c1, true, p_din_lat);
                    // ic2 -> Pool1[3200..3679] (waits prev DOUT(ic2) which already finished during ic1!), overlapping DIN(p3_in of si+1)!
                    emit_conv_i8_all_tiles(ic2, WAIT_C | ((si > 0u) ? WAIT_DOUT : 0u), 0u, p0_cur, rs80_512, 1u, 3200u, rs80_128, 8u, 0u,
                                           oh_s, 80u, oh_s, 80u, false, 0u, 0u, true, p_din_p3);
                    emit(make_cmd_dout(WAIT_C, 2u, (V3Mem::B2_CSP_C2 >> 4) + y0 * 640u,
                                       1u, false, 640u, 640u, 3200u, 80u, 8u, rs80_128, oh_s, oh_s * 640u));
                    y0 += oh_s;
                }
                // Pass 2: whole-frame 80x80x128 directly from Pool1[0..3199]! b0 -> Pool0 -> b1 -> Pool1 -> b2 -> Pool0[0..3199]!
                // During b2 (reads Pool1[0..3199], writes Pool0[0..3199]), pre-load C2[0..19] into Pool1[3200..3999]!
                uint32_t lut_b0 = luts.get_lut8_beat(2, layers[ib0].out_scale, layers[ib1].in_scale);
                uint32_t lut_b1 = luts.get_lut8_beat(2, layers[ib1].out_scale, layers[ib2].in_scale);
                emit_conv_i8_all_tiles(ib0, WAIT_C | WAIT_DOUT, 1u, 0u, rs80_128, 0u, 0u, rs80_128, 8u, 0u, 80u, 80u, 80u, 80u, false, 2u, lut_b0);
                emit_conv_i8_all_tiles(ib1, WAIT_C,             0u, 0u, rs80_128, 1u, 0u, rs80_128, 8u, 0u, 80u, 80u, 80u, 80u, false, 2u, lut_b1);
                V3Cmd256 din_c2_0 = make_cmd_din(WAIT_DIN, 2u, V3Mem::B2_CSP_C2 >> 4,
                                                 1u, PACK_RAW, false, false, false, 640u, 640u, 3200u, 80u, 8u, rs80_128, 8u, 0u, 20u);
                emit_conv_i8_all_tiles(ib2, WAIT_C,             1u, 0u, rs80_128, 0u, 0u, rs80_128, 8u, 0u, 80u, 80u, 80u, 80u, false, 0u, 0u, true, &din_c2_0);

                // Pass 3: 4 strips of oh=20 — b2 stays 100% resident in Pool0[0..3199] (ZERO b2 DDR4!),
                // LUT16 reads A=Pool0[y0*40], B=Pool1[3200..3999] (src_b_base=3200u!), writes Pool0[3200..3999], ic3 ping-pongs Pool1[0/1600]!
                uint32_t l16a = luts.get_lut16_beat(2, layers[ib2].out_scale, layers[ic3].in_scale);
                uint32_t l16b = luts.get_lut16_beat(2, layers[ic2].out_scale, layers[ic3].in_scale);
                ensure_lut16(l16a, l16b, WAIT_C | WAIT_W);
                uint32_t lut_c3 = luts.get_lut8_beat(2, layers[ic3].out_scale, layers[id_ds0].in_scale);

                for (uint32_t si = 0u; si < 4u; ++si) {
                    uint32_t y0_p3 = si * 20u;
                    uint32_t p1_cur = (si & 1u) ? 1600u : 0u;
                    if (si > 0u) {
                        // Overlap DIN(C2[si] -> Pool1[3200..3999]) with DOUT(P3[si-1] reading Pool1[p1_prev])!
                        emit(make_cmd_din(WAIT_C, 2u, (V3Mem::B2_CSP_C2 >> 4) + y0_p3 * 640u,
                                          1u, PACK_RAW, false, false, false, 640u, 640u, 3200u, 80u, 8u, rs80_128, 8u, 0u, 20u));
                    }
                    uint32_t lut_wm = (si == 0u) ? (WAIT_C | WAIT_W | WAIT_DIN) : (WAIT_DIN | WAIT_DOUT);
                    emit(make_cmd_compute(
                        lut_wm, COP_VEC_LUT16, 0u, false, 0u, 0u, 0u,
                        false, false, false, 0u, false, false, false, 3200u, false, false,
                        20u, 80u, 20u, 80u, 8u, y0_p3 * rs80_128, 3200u, 0u, 0u, 0u, 0u, rs80_128, rs80_128, 8u, 0u
                    ));
                    emit_conv_i8_all_tiles(ic3, WAIT_C, 0u, 3200u, rs80_128, 1u, p1_cur, rs80_256, 16u, 0u,
                                           20u, 80u, 20u, 80u, false, 2u, lut_c3);
                    emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 2u, (V3Mem::B2_P3 >> 4) + y0_p3 * 1280u,
                                       1u, false, 1280u, 1280u, p1_cur, 80u, 16u, rs80_256, 20u, 20u * 1280u));
                }
                record_yield_point(ccfm_slices, cc_s0);
            }

            // D. downsample_convs.0 (80x80 -> 40x40, s=2, pad=1, 4 strips oh=10: ih<=22 -> 22*80=1760<=2048, full Pool0+Pool1 ping-pong!) -> B2_DS0
            {
                int id_ds0 = lid("encoder.downsample_convs.0.conv");
                float s_pan0_in = layers[lid("encoder.pan_blocks.0.conv1.conv")].in_scale;
                uint32_t lut_ds0 = luts.get_lut8_beat(2, layers[id_ds0].out_scale, s_pan0_in);
                // Pre-load strip 0 (y0=0 -> yi0=0, yi1=19 -> ih=20)
                emit(make_cmd_din(WAIT_ALL, 2u, V3Mem::B2_P3 >> 4,
                                  0u, PACK_RAW, false, false, false, 1280u, 1280u, 0u, 80u, 16u, rs80_256, 16u, 0u, 20u));
                for (uint32_t si = 0u; si < 4u; ++si) {
                    uint32_t y0 = si * 10u;
                    uint32_t yi0 = (y0 == 0u) ? 0u : (2u * y0 - 1u);
                    uint32_t yi1 = std::min<uint32_t>(79u, 2u * (y0 + 9u) + 1u);
                    uint32_t ih  = yi1 - yi0 + 1u;
                    uint32_t p0_cur = (si & 1u) ? 2048u : 0u;
                    uint32_t p1_cur = (si & 1u) ? 2048u : 0u;
                    V3Cmd256 din_nxt{};
                    const V3Cmd256* p_din_nxt = nullptr;
                    if (si + 1u < 4u) {
                        uint32_t ny0  = y0 + 10u;
                        uint32_t nyi0 = 2u * ny0 - 1u;
                        uint32_t nyi1 = std::min<uint32_t>(79u, 2u * (ny0 + 9u) + 1u);
                        uint32_t nih  = nyi1 - nyi0 + 1u;
                        din_nxt = make_cmd_din(WAIT_DIN, 2u, (V3Mem::B2_P3 >> 4) + nyi0 * 1280u,
                                               0u, PACK_RAW, false, false, false, 1280u, 1280u, p0_cur ^ 2048u, 80u, 16u, rs80_256, 16u, 0u, nih);
                        p_din_nxt = &din_nxt;
                    }
                    emit_conv_i8_all_tiles(id_ds0, WAIT_DIN | ((si > 0u) ? WAIT_C : 0u), 0u, p0_cur, rs80_256, 1u, p1_cur, rs40_256, 16u, 0u,
                                           10u, 40u, ih, 80u, (y0 > 0u), 2u, lut_ds0, true, p_din_nxt);
                    emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 2u, (V3Mem::B2_DS0 >> 4) + y0 * 640u,
                                       1u, false, 640u, 640u, p1_cur, 40u, 16u, rs40_256, 10u, 10u * 640u));
                }
                record_yield_point(ccfm_slices, cc_s0);
            }

            // E. pan_blocks.0 (whole 40x40 on-chip!) -> B2_P4 + direct on-chip downsample_convs.1 -> pan_blocks.1!
            {
                int id_ds1 = lid("encoder.downsample_convs.1.conv");
                emit(make_cmd_din(WAIT_ALL, 2u, V3Mem::B2_DS0 >> 4, 0u, PACK_RAW, false, false, false,
                                  640u, 640u, 0u, 40u, 16u, rs40_512, 32u, 0u, 40u));
                emit(make_cmd_din(WAIT_DIN, 2u, V3Mem::B2_LAT1 >> 4, 0u, PACK_RAW, false, false, false,
                                  640u, 640u, 0u, 40u, 16u, rs40_512, 32u, 16u, 40u));
                emit_csp_onchip_whole("encoder.pan_blocks.0", 40u, 40u, layers[id_ds1].in_scale);
                // Dump p4 (Pool1[0..1919]) to B2_P4
                emit(make_cmd_dout(WAIT_C, 2u, V3Mem::B2_P4 >> 4, 1u, false, 640u, 640u, 0u, 40u, 16u, rs40_256, 40u, 40u * 640u));

                // F. downsample_convs.1 directly from Pool1[0] -> Pool0[0] with dst_ch_blks=32, dst_rstride=rs20_512, dst_cb_off=0!
                float s_pan1_in = layers[lid("encoder.pan_blocks.1.conv1.conv")].in_scale;
                uint32_t lut_ds1 = luts.get_lut8_beat(2, layers[id_ds1].out_scale, s_pan1_in);
                emit_conv_i8_all_tiles(id_ds1, WAIT_DOUT, 1u, 0u, rs40_256, 0u, 0u, rs20_512, 32u, 0u,
                                       20u, 20u, 40u, 40u, false, 2u, lut_ds1);
                // Load lat0 + DIN_LUT(SiLU -> s_pan1_in) into Pool0[0] at dst_cb_off=16!
                uint32_t din_lut_lat0_pan1 = luts.get_lut8_beat(2, layers[id_lat0].out_scale, s_pan1_in);
                ensure_din_lut(din_lut_lat0_pan1, WAIT_C | WAIT_W);
                emit(make_cmd_din(WAIT_W | WAIT_C, 2u, V3Mem::B2_LAT0 >> 4, 0u, PACK_RAW, true, false, false,
                                  320u, 320u, 0u, 20u, 16u, rs20_512, 32u, 16u, 20u));

                // G. pan_blocks.1 (whole 20x20 on-chip!) -> Pool1[0] holds p5!
                int id_dip2 = lid("decoder.input_proj.2.conv");
                emit_csp_onchip_whole("encoder.pan_blocks.1", 20u, 20u, layers[id_dip2].in_scale);

                // H. decoder.input_proj.{2,1,0} -> contiguous BASE2.B2_A_MEM_I8 (all in vp_in_scale = 0.039072!)
                int vp_ids[3] = {
                    lid("decoder.decoder.layers.0.cross_attn.value_proj"),
                    lid("decoder.decoder.layers.1.cross_attn.value_proj"),
                    lid("decoder.decoder.layers.2.cross_attn.value_proj")
                };
                float mem_s = layers[vp_ids[0]].in_scale;

                // input_proj.2 directly from Pool1[0] -> Pool0[0] -> B2_A_MEM_I8 + 8000*256
                uint32_t lut_dip2 = luts.get_lut8_beat(0, layers[id_dip2].out_scale, mem_s);
                emit_conv_i8_all_tiles(id_dip2, WAIT_C, 1u, 0u, rs20_256, 0u, 0u, rs20_256, 16u, 0u,
                                       20u, 20u, 20u, 20u, false, 2u, lut_dip2);
                emit(make_cmd_dout(WAIT_C, 2u, (V3Mem::B2_A_MEM_I8 >> 4) + 8000u * 16u,
                                   0u, false, 320u, 320u, 0u, 20u, 16u, rs20_256, 20u, 20u * 320u));

                // input_proj.1 (40x40, B2_P4 -> Pool0 -> Pool1 -> B2_A_MEM_I8 + 6400*256)
                int id_dip1 = lid("decoder.input_proj.1.conv");
                bool dip1_same = (std::fabs(layers[id_dip1].out_scale - mem_s) <= 1e-6f * mem_s);
                uint32_t lut_dip1 = dip1_same ? 0u : luts.get_lut8_beat(0, layers[id_dip1].out_scale, mem_s);
                emit(make_cmd_din(WAIT_DOUT, 2u, V3Mem::B2_P4 >> 4, 0u, PACK_RAW, false, false, false,
                                  640u, 640u, 0u, 40u, 16u, rs40_256, 16u, 0u, 40u));
                emit_conv_i8_all_tiles(id_dip1, WAIT_DIN, 0u, 0u, rs40_256, 1u, 0u, rs40_256, 16u, 0u,
                                       40u, 40u, 40u, 40u, false, dip1_same ? 0u : 2u, lut_dip1);
                emit(make_cmd_dout(WAIT_C, 2u, (V3Mem::B2_A_MEM_I8 >> 4) + 6400u * 16u,
                                   1u, false, 640u, 640u, 0u, 40u, 16u, rs40_256, 40u, 40u * 640u));
                record_yield_point(ccfm_slices, cc_s0);

                // input_proj.0 (80x80, 4 strips oh=20, full Pool0[0/2048] + Pool1[0/2048] ping-pong!) -> B2_A_MEM_I8 + 0
                // On final strip (si==3, reading Pool0[2048]), pre-loads value_proj strip 0 (tokens 0..2047 already committed by si=0,1!) into Pool0[0..2047]!
                const uint32_t strip_rows[5] = {128u, 128u, 128u, 128u, 13u};
                int id_dip0 = lid("decoder.input_proj.0.conv");
                uint32_t lut_dip0 = luts.get_lut8_beat(0, layers[id_dip0].out_scale, mem_s);
                emit(make_cmd_din(WAIT_ALL, 2u, V3Mem::B2_P3 >> 4,
                                  0u, PACK_RAW, false, false, false, 1280u, 1280u, 0u, 80u, 16u, rs80_256, 16u, 0u, 20u));
                for (uint32_t si = 0u; si < 4u; ++si) {
                    uint32_t y0 = si * 20u;
                    uint32_t p0_cur = (si & 1u) ? 2048u : 0u;
                    uint32_t p1_cur = (si & 1u) ? 2048u : 0u;
                    V3Cmd256 din_nxt{};
                    if (si + 1u < 4u) {
                        din_nxt = make_cmd_din(WAIT_DIN, 2u, (V3Mem::B2_P3 >> 4) + (y0 + 20u) * 1280u,
                                               0u, PACK_RAW, false, false, false, 1280u, 1280u, p0_cur ^ 2048u, 80u, 16u, rs80_256, 16u, 0u, 20u);
                    } else {
                        // Overlap value_proj strip 0 DIN (tokens 0..2047 -> Pool0[0..2047]) with input_proj.0 strip 3 COMPUTE!
                        din_nxt = make_cmd_din(WAIT_DIN, 2u, V3Mem::B2_A_MEM_I8 >> 4,
                                               0u, PACK_RAW, false, false, false, 256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, strip_rows[0]);
                    }
                    emit_conv_i8_all_tiles(id_dip0, WAIT_DIN | ((si > 0u) ? WAIT_C : 0u), 0u, p0_cur, rs80_256, 1u, p1_cur, rs80_256, 16u, 0u,
                                           20u, 80u, 20u, 80u, false, 2u, lut_dip0, true, &din_nxt);
                    emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 2u, (V3Mem::B2_A_MEM_I8 >> 4) + y0 * 1280u,
                                       1u, false, 1280u, 1280u, p1_cur, 80u, 16u, rs80_256, 20u, 20u * 1280u));
                }

                // I. 3x cross_attn.value_proj (8400 = 525x16, 128-row half-pool ping-pong: W || DIN || COMPUTE || DOUT!)
                // Strip 0 is already loaded in Pool0[0..2047]; DOUT(input_proj.0 si=3) reads Pool1[2048..] while vp(0,0) writes Pool1[0..2047]!
                const uint32_t val_bases[3]  = {V3Mem::B3_VAL_I8_0, V3Mem::B3_VAL_I8_1, V3Mem::B3_VAL_I8_2};
                uint32_t tok0 = 0u;
                for (int si = 0; si < 5; ++si) {
                    uint32_t rows   = strip_rows[si];
                    uint32_t n_tok  = rows * 16u;
                    uint32_t p0_cur = (si & 1) ? 2048u : 0u;
                    uint32_t p0_nxt = p0_cur ^ 2048u;
                    V3Cmd256 din_next{};
                    const V3Cmd256* p_din_next = nullptr;
                    if (si + 1 < 5) {
                        uint32_t nxt_rows = strip_rows[si + 1];
                        // On si==0, wait WAIT_DOUT so input_proj.0 si=3 (tokens 4800..6399) finished before DIN(si=1) or si=2 reads it!
                        uint32_t d_wm = WAIT_DIN | ((si == 0) ? WAIT_DOUT : 0u);
                        din_next = make_cmd_din(d_wm, 2u, (V3Mem::B2_A_MEM_I8 >> 4) + (tok0 + n_tok) * 16u,
                                                0u, PACK_RAW, false, false, false, 256u, 256u, p0_nxt, 16u, 16u, 16u, 16u, 0u, nxt_rows);
                        p_din_next = &din_next;
                    }
                    for (int li = 0; li < 3; ++li) {
                        uint32_t p1_cur = ((si * 3 + li) & 1) ? 2048u : 0u;
                        uint32_t c_wm   = (li == 0) ? (WAIT_DIN | WAIT_C) : WAIT_C;
                        emit_conv_i8_all_tiles(vp_ids[li], c_wm, 0u, p0_cur, 16u, 1u, p1_cur, 16u, 16u, 0u,
                                               rows, 16u, rows, 16u, false, 0u, 0u, true,
                                               (li == 0) ? p_din_next : nullptr);
                        emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 3u, (val_bases[li] >> 4) + tok0 * 16u,
                                           1u, false, 256u, 256u, p1_cur, 16u, 16u, 16u, rows, n_tok * 16u));
                    }
                    tok0 += n_tok;
                }
                record_yield_point(ccfm_slices, cc_s0);

                // J. enc_output.proj (8400 = 525x16, 128-row half-pool Pool0 ping-pong + Pool1 tile ping-pong!)
                int id_ep = lid("decoder.enc_output.proj");
                const HwBenchTileDesc* ep_ts = tiles.data() + layers[id_ep].tile_start;
                ensure_vmask(WAIT_ALL);
                emit(make_cmd_din(WAIT_W, 2u, V3Mem::B2_A_MEM_I8 >> 4,
                                  0u, PACK_RAW, false, false, true, 256u, 256u,
                                  0u, 16u, 16u, 16u, 16u, 0u, strip_rows[0], 0u, 0u));
                tok0 = 0u;
                for (int si = 0; si < 5; ++si) {
                    uint32_t rows = strip_rows[si];
                    uint32_t n_tok = rows * 16u;
                    uint32_t tile_rows = rows * 2u;
                    uint32_t tile_beats = n_tok * 4u;
                    uint32_t p0_cur = (si & 1) ? 2048u : 0u;
                    uint32_t p0_nxt = p0_cur ^ 2048u;
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        const auto& Ti = ep_ts[ti];
                        uint32_t cur_b = (ti & 1u) ? 2048u : 0u;
                        emit(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 3u,
                            WTGT_WBUF0, Ti.w0_off >> 4, Ti.w0_bytes >> 4, 0u,
                            WTGT_WBUF1, Ti.w1_off >> 4, Ti.w1_bytes >> 4, 0u,
                            WTGT_PARAM, Ti.param_off >> 4, Ti.param_bytes >> 4, 0u));
                        // On si>0, prev strip's final tile 7 DOUT reads Pool1[2048]; ti==0 writes Pool1[0] (DISJOINT!), only ti==1 needs WAIT_DOUT!
                        uint32_t c_wm = WAIT_W | ((ti == 0u) ? WAIT_DIN : 0u) | ((ti >= 2u || (si > 0 && ti == 1u)) ? WAIT_DOUT : 0u);
                        emit(make_cmd_compute(
                            c_wm, COP_PE_DENSE, 0u, true, 0u, 1u, 0u,
                            false, false, false, 0u, false, true, false, 0u, false, false,
                            rows, 16u, rows, 16u, 32u, p0_cur, cur_b, 0u, 0u, 0u, 0u, 16u, 2u, 2u, 0u
                        ));
                        // Overlap DIN(si+1 -> Pool0[p0_nxt]) right after tile 0 launches!
                        if (ti == 0u && si + 1 < 5) {
                            uint32_t nxt_rows = strip_rows[si + 1];
                            emit(make_cmd_din(WAIT_DIN, 2u, (V3Mem::B2_A_MEM_I8 >> 4) + (tok0 + n_tok) * 16u,
                                              0u, PACK_RAW, false, false, true, 256u, 256u,
                                              p0_nxt, 16u, 16u, 16u, 16u, 0u, nxt_rows, 0u, tok0 + n_tok));
                        }
                        if (ti > 0u) {
                            uint32_t prev_b = ((ti - 1u) & 1u) ? 2048u : 0u;
                            uint32_t ddr_b = (V3Mem::B3_ENC_PROJ16 >> 4) + ((ti - 1u) * 8400u + tok0) * 4u;
                            emit(make_cmd_dout(WAIT_DOUT, 3u, ddr_b, 1u, false, 32u, 32u, prev_b, 16u, 2u, 2u, tile_rows, tile_beats));
                        }
                    }
                    uint32_t last_ddr = (V3Mem::B3_ENC_PROJ16 >> 4) + (7u * 8400u + tok0) * 4u;
                    emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 3u, last_ddr, 1u, false, 32u, 32u, 2048u, 16u, 2u, 2u, tile_rows, tile_beats));
                    tok0 += n_tok;
                }
            }
        }
        end_seg(SEG_CCFM_ENC_VALPROJ);
        ccfm_slices.push_back({cc_s0, segs[SEG_CCFM_ENC_VALPROJ].pc_end, true});

        // =====================================================================
        // SEGMENT 8: SEG_ENC_SCORE_ARGMAX (enc_score_head + 120-LUT ArgMax20!)
        // =====================================================================
        begin_seg(SEG_ENC_SCORE_ARGMAX);
        {
            int id_es = lid("decoder.enc_score_head");
            const auto& T_es = tiles[layers[id_es].tile_start];
            const uint32_t strip_rows[5] = {120u, 120u, 120u, 120u, 45u};
            // Overlap LOAD_W (HP0) || DIN(strip 0, HP1)!
            emit(make_cmd_load_w(WAIT_ALL, 0u, 3u,
                WTGT_WBUF0, T_es.w0_off >> 4, T_es.w0_bytes >> 4, 0u,
                WTGT_WBUF1, T_es.w1_off >> 4, T_es.w1_bytes >> 4, 0u,
                WTGT_PARAM, T_es.param_off >> 4, T_es.param_bytes >> 4, 0u));
            emit(make_cmd_din(WAIT_NONE, 1u, V3Mem::B1_SCORE_I8 >> 4,
                              0u, PACK_RAW, false, false, false, 256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, strip_rows[0]));
            uint32_t tok0 = 0u;
            for (int si = 0; si < 5; ++si) {
                uint32_t rows = strip_rows[si];
                uint32_t n_tok = rows * 16u;
                uint32_t p0_b = (si & 1) ? 2048u : 0u;
                uint32_t p1_b = (si & 1) ? 2048u : 0u;
                uint32_t c_wm = WAIT_DIN | WAIT_C | ((si == 0) ? WAIT_W : 0u) | ((si >= 2) ? WAIT_DOUT : 0u);
                emit(make_cmd_compute(
                    c_wm, COP_PE_DENSE, 0u, true, 0u, 1u, 0u,
                    false, false, false, 0u, false, true, false, 0u, false, false,
                    rows, 16u, rows, 16u, 32u, p0_b, p1_b, 0u, 0u, 0u, 0u, 16u, 2u, 2u, 0u
                ));
                if (si + 1 < 5) {
                    emit(make_cmd_din(WAIT_DIN, 1u, (V3Mem::B1_SCORE_I8 >> 4) + (tok0 + n_tok) * 16u,
                                      0u, PACK_RAW, false, false, false, 256u, 256u, p0_b ^ 2048u, 16u, 16u, 16u, 16u, 0u, strip_rows[si + 1]));
                }
                if (si > 0) {
                    uint32_t prev_rows = strip_rows[si - 1];
                    uint32_t prev_tok  = prev_rows * 16u;
                    uint32_t prev_b    = ((si - 1) & 1) ? 2048u : 0u;
                    emit(make_cmd_dout(WAIT_DOUT, 3u, (V3Mem::B3_ARGMAX20 >> 4) + ((tok0 - prev_tok) >> 2),
                                       1u, true, 32u, 32u, prev_b, 16u, 2u, 2u, prev_rows * 2u, prev_tok * 4u));
                }
                tok0 += n_tok;
            }
            // Drain final strip (si == 4, p1_b = 0, 45 rows = 720 tokens)
            emit(make_cmd_dout(WAIT_C | WAIT_DOUT, 3u, (V3Mem::B3_ARGMAX20 >> 4) + ((8400u - 720u) >> 2),
                               1u, true, 32u, 32u, 0u, 16u, 2u, 2u, 90u, 720u * 4u));
        }
        end_seg(SEG_ENC_SCORE_ARGMAX);

        // =====================================================================
        // SEGMENTS 9..41: 33 Decoder 100-Query Linear Sub-Segments
        // =====================================================================
        compile_dec_linear_seg(SEG_DEC_ENC_BBOX0, lid("decoder.enc_bbox_head.layers.0"));
        compile_dec_linear_seg(SEG_DEC_ENC_BBOX1, lid("decoder.enc_bbox_head.layers.1"));
        compile_dec_linear_seg(SEG_DEC_ENC_BBOX2, lid("decoder.enc_bbox_head.layers.2"));
        compile_dec_linear_seg(SEG_DEC_QP0, lid("decoder.query_pos_head.layers.0"));
        compile_dec_linear_seg(SEG_DEC_QP1, lid("decoder.query_pos_head.layers.1"));

        const int dec_base_seg[3] = {SEG_DEC_L0_QK, SEG_DEC_L1_QK, SEG_DEC_L2_QK};
        for (int li = 0; li < 3; ++li) {
            std::string p  = "decoder.decoder.layers." + std::to_string(li);
            std::string bp = "decoder.dec_bbox_head."  + std::to_string(li);
            int sb = dec_base_seg[li];
            compile_dec_linear_seg(sb + 0, lid(p + ".self_attn.q_proj"), lid(p + ".self_attn.k_proj"));
            compile_dec_linear_seg(sb + 1, lid(p + ".self_attn.v_proj"));
            compile_dec_linear_seg(sb + 2, lid(p + ".self_attn.out_proj"));
            compile_dec_linear_seg(sb + 3, lid(p + ".cross_attn.sampling_offsets"), lid(p + ".cross_attn.attention_weights"));
            compile_dec_linear_seg(sb + 4, lid(p + ".cross_attn.output_proj"));
            compile_dec_ffn_seg   (sb + 5, lid(p + ".linear1"), lid(p + ".linear2"));
            compile_dec_linear_seg(sb + 6, lid(bp + ".layers.0"));
            compile_dec_linear_seg(sb + 7, lid(bp + ".layers.1"));
            compile_dec_linear_seg(sb + 8, lid(bp + ".layers.2"));
        }
        compile_dec_linear_seg(SEG_DEC_SCORE2, lid("decoder.dec_score_head.2"));
        return (cmds.size() <= CMD_BRAM_DEPTH) ? 0 : -301;
    }
};

// =============================================================================
// Lightweight Per-Slot PS FrameArena (~380 KB/slot! Zero 8.6 MB f_out_mem!)
// =============================================================================
struct FrameArenaV3 {
    bool allocated = false;
    std::vector<float>  f_lfm_u;     // 400 * 256
    std::vector<int8_t> a_lfm_bx;    // 400 * 256
    std::vector<int8_t> a_lfm_dw;    // 400 * 256
    // 100-query Decoder FP32 scratch
    std::vector<float>  f_tgt, f_tgt_next, f_top_anc, f_eb0, f_eb1, f_eb2, f_ref;
    std::vector<float>  f_qp0, f_qp, f_qin, f_Q, f_K, f_V, f_sa, f_sa_out;
    std::vector<float>  f_offs, f_aw_raw, f_aw, f_locs, f_ca, f_ca_out, f_ff1;
    std::vector<float>  f_db0, f_db1, f_delta, f_logits;

    void ensure_allocated() {
        if (allocated) return;
        f_lfm_u.assign(400u * 256u, 0.0f);
        a_lfm_bx.assign(400u * 256u, 0);
        a_lfm_dw.assign(400u * 256u, 0);
        f_tgt.assign(100u * 256u, 0.0f);
        f_tgt_next.assign(100u * 256u, 0.0f);
        f_top_anc.assign(100u * 4u, 0.0f);
        f_eb0.assign(100u * 256u, 0.0f);
        f_eb1.assign(100u * 256u, 0.0f);
        f_eb2.assign(100u * 4u, 0.0f);
        f_ref.assign(100u * 4u, 0.0f);
        f_qp0.assign(100u * 512u, 0.0f);
        f_qp.assign(100u * 256u, 0.0f);
        f_qin.assign(100u * 256u, 0.0f);
        f_Q.assign(100u * 256u, 0.0f);
        f_K.assign(100u * 256u, 0.0f);
        f_V.assign(100u * 256u, 0.0f);
        f_sa.assign(100u * 256u, 0.0f);
        f_sa_out.assign(100u * 256u, 0.0f);
        f_offs.assign(100u * 192u, 0.0f);
        f_aw_raw.assign(100u * 96u, 0.0f);
        f_aw.assign(100u * 96u, 0.0f);
        f_locs.assign(100u * 192u, 0.0f);
        f_ca.assign(100u * 256u, 0.0f);
        f_ca_out.assign(100u * 256u, 0.0f);
        f_ff1.assign(100u * 256u, 0.0f);
        f_db0.assign(100u * 256u, 0.0f);
        f_db1.assign(100u * 256u, 0.0f);
        f_delta.assign(100u * 4u, 0.0f);
        f_logits.assign(100u * 20u, 0.0f);
        allocated = true;
    }
};

// =============================================================================
// V3.0 Hardware Engine Context (Single rtdetr_accel_0, 0 AXI DMAs, Up to N=6 Slots!)
// =============================================================================
static constexpr int V3_MAX_SLOTS = 6;

struct HwEngineCtx {
    int use_sim = 1;
    int mem_fd  = -1;
    volatile uint32_t* accel_reg = nullptr;

    // 4-Base CMA pointers
    uint8_t* wgt_virt       = nullptr; uint64_t wgt_phys       = 0; uint32_t wgt_size       = 0; uint32_t wgt_bin_bytes = 0;
    uint8_t* cmd_virt       = nullptr; uint64_t cmd_phys       = 0; uint32_t cmd_size       = 0;
    uint8_t* trans_virt     = nullptr; uint64_t trans_phys     = 0; uint32_t trans_size     = 0;
    int      num_slots      = 1;
    uint8_t* slot_in_virt[V3_MAX_SLOTS]  = {};
    uint64_t slot_in_phys[V3_MAX_SLOTS]  = {};
    uint32_t slot_in_size     = 0;
    uint8_t* slot_out_virt[V3_MAX_SLOTS] = {};
    uint64_t slot_out_phys[V3_MAX_SLOTS] = {};
    uint32_t slot_out_size    = 0;

    // Owned fallback buffers if legacy/sim caller passed null for cmd/trans/slots
    std::vector<uint8_t> owned_cmd;
    std::vector<uint8_t> owned_trans;
    std::vector<uint8_t> owned_slot_in[V3_MAX_SLOTS];
    std::vector<uint8_t> owned_slot_out[V3_MAX_SLOTS];

    // Compiled V3.0 Program & Metadata
    std::vector<HwLayerMetaDesc> layers;
    std::vector<HwBenchTileDesc> layer_tiles;
    std::unordered_map<std::string, int> name_to_id;
    std::vector<float>   anchors;
    std::vector<uint8_t> valid_mask;
    V3StaticLutPool      lut_pool;
    std::vector<V3Cmd256> prog_cmds;
    std::vector<V3SegRange> segs;
    std::vector<V3SegRange> bb_slices;
    std::vector<V3SegRange> ccfm_slices;
    V3AuditResult        gate1_audit;
    bool                 program_loaded = false;

    SimStateV3*  sim = nullptr;
    struct PriorityPlGate {
        std::mutex mtx;
        std::condition_variable cv;
        bool busy = false;
        struct Waiter { int prio; uint64_t seq; uint64_t ticket; };
        std::vector<Waiter> waiters;
        uint64_t next_ticket = 1;

        void lock(int prio, uint64_t frame_seq) {
            std::unique_lock<std::mutex> ul(mtx);
            if (!busy && waiters.empty()) { busy = true; return; }
            const uint64_t my_t = next_ticket++;
            waiters.push_back({prio, frame_seq, my_t});
            cv.wait(ul, [&]() {
                if (busy) return false;
                const Waiter* best = &waiters[0];
                for (size_t i = 1; i < waiters.size(); ++i) {
                    const Waiter& w = waiters[i];
                    if (w.prio > best->prio ||
                        (w.prio == best->prio && (w.seq < best->seq || (w.seq == best->seq && w.ticket < best->ticket)))) {
                        best = &w;
                    }
                }
                return best->ticket == my_t;
            });
            for (size_t i = 0; i < waiters.size(); ++i) {
                if (waiters[i].ticket == my_t) {
                    waiters[i] = waiters.back();
                    waiters.pop_back();
                    break;
                }
            }
            busy = true;
        }
        void unlock() {
            { std::lock_guard<std::mutex> lg(mtx); busy = false; }
            cv.notify_all();
        }
        // Fast-path yield between BB/CCFM micro-slices: zero unlock/wakeup if no higher-prio waiter!
        bool yield_if_higher(int my_prio, uint64_t frame_seq) {
            {
                std::lock_guard<std::mutex> lg(mtx);
                bool has_higher = false;
                for (const auto& w : waiters) {
                    if (w.prio > my_prio) { has_higher = true; break; }
                }
                if (!has_higher) return false;
            }
            unlock();
            lock(my_prio, frame_seq);
            return true;
        }
    };
    struct PlGateGuard {
        PriorityPlGate& gate;
        PlGateGuard(PriorityPlGate& g, int prio, uint64_t seq) : gate(g) { gate.lock(prio, seq); }
        ~PlGateGuard() { gate.unlock(); }
    };
    std::mutex     base2_mutex; // Strict lock order: base2_mutex -> pl_gate (only BB & CCFM touch BASE2!)
    PriorityPlGate pl_gate;
    std::mutex     ps_omp_mutex;
    uint32_t       seg_est_us[64] = {};
    FrameArenaV3   arenas[V3_MAX_SLOTS];

    ~HwEngineCtx() {
        delete sim;
#ifdef __linux__
        if (accel_reg) munmap(const_cast<uint32_t*>(accel_reg), 0x10000);
        if (mem_fd >= 0) close(mem_fd);
#endif
    }

    inline uint32_t rd(uint32_t byte_off) const {
        return accel_reg[byte_off >> 2];
    }
    inline void wr(uint32_t byte_off, uint32_t val) const {
        accel_reg[byte_off >> 2] = val;
    }

    int quiesce_and_soft_reset() {
        if (use_sim) return 0;
        wr(REG_CTRL, CTRL_SOFT_RST);
        for (uint32_t i = 0; i < 5000000u; ++i) {
            uint32_t st = rd(REG_STATUS);
            if ((st & STAT_AXI_QUIESCED) && !(st & (STAT_CMD_BUSY | STAT_C_BUSY | STAT_W_BUSY | STAT_DIN_BUSY | STAT_DOUT_BUSY))) {
                wr(REG_CTRL, CTRL_CLR_ERR);
                hw_mem_barrier();
                (void)rd(REG_STATUS); // ensure Q_RESET_CORE -> Q_IDLE (core_rst_n=1, quiesce_req=0) settles
                return 0;
            }
        }
        std::fprintf(stderr, "[V3.0] quiesce_and_soft_reset timeout: STATUS=0x%08x AXI_DBG=0x%08x\n",
                     rd(REG_STATUS), rd(REG_AXI_DBG));
        return -50;
    }

    int upload_cmd_bram(const V3Cmd256* cmds_ptr, uint32_t n_cmds) {
        if (n_cmds == 0u || n_cmds > CMD_BRAM_DEPTH) return -51;
        if (use_sim) {
            std::memcpy(sim->cmd_bram.data(), cmds_ptr, static_cast<size_t>(n_cmds) * sizeof(V3Cmd256));
            return 0;
        }
        if (!cmd_virt || cmd_size < n_cmds * sizeof(V3Cmd256)) return -52;
        std::memcpy(cmd_virt, cmds_ptr, static_cast<size_t>(n_cmds) * sizeof(V3Cmd256));
        dcache_clean_range(cmd_virt, static_cast<size_t>(n_cmds) * sizeof(V3Cmd256));
        wr(REG_CMD_LOAD_ADDR_LO, static_cast<uint32_t>(cmd_phys & 0xFFFFFFFFULL));
        // RTL CSR_CMD_LOAD_ADDR_HI (0x70): [7:0] = phys[39:32], [28:16] = cmd_load_count (1..4096)
        const uint32_t hi_word = static_cast<uint32_t>((cmd_phys >> 32) & 0xFFULL)
                               | ((n_cmds & 0x1FFFu) << 16);
        wr(REG_CMD_LOAD_ADDR_HI, hi_word);
        wr(REG_CMD_PC_RANGE, ((n_cmds - 1u) & 0xFFFu) << 16); // pc_start=0, pc_end=n_cmds-1
        hw_mem_barrier();
        wr(REG_CTRL, CTRL_CMD_LOAD_START);
        for (uint32_t i = 0; i < 20000000u; ++i) {
            uint32_t st = rd(REG_STATUS);
            if (st & (STAT_ERR_AXI_RESP | STAT_ERR_WDOG)) {
                std::fprintf(stderr, "[V3.0] upload_cmd_bram err: n=%u phys=0x%llx STATUS=0x%08x AXI_DBG=0x%08x\n",
                             n_cmds, static_cast<unsigned long long>(cmd_phys), st, rd(REG_AXI_DBG));
                quiesce_and_soft_reset();
                return -53;
            }
            if ((st & STAT_CMD_LOAD_DONE) && !(st & STAT_CMD_LOAD_BUSY)) return 0;
        }
        std::fprintf(stderr, "[V3.0] upload_cmd_bram timeout: n=%u phys=0x%llx STATUS=0x%08x AXI_DBG=0x%08x\n",
                     n_cmds, static_cast<unsigned long long>(cmd_phys), rd(REG_STATUS), rd(REG_AXI_DBG));
        quiesce_and_soft_reset();
        return -54;
    }

    void bind_bases_locked(int slot) {
        if (use_sim) {
            sim->base_ptr[0] = wgt_virt;              sim->base_len[0] = wgt_size;
            sim->base_ptr[1] = slot_in_virt[slot];    sim->base_len[1] = slot_in_size;
            sim->base_ptr[2] = trans_virt;            sim->base_len[2] = trans_size;
            sim->base_ptr[3] = slot_out_virt[slot];   sim->base_len[3] = slot_out_size;
        } else {
            wr(REG_BASE0_LO, static_cast<uint32_t>(wgt_phys & 0xFFFFFFFFULL));
            wr(REG_BASE0_HI, static_cast<uint32_t>((wgt_phys >> 32) & 0xFFULL));
            wr(REG_BASE1_LO, static_cast<uint32_t>(slot_in_phys[slot] & 0xFFFFFFFFULL));
            wr(REG_BASE1_HI, static_cast<uint32_t>((slot_in_phys[slot] >> 32) & 0xFFULL));
            wr(REG_BASE2_LO, static_cast<uint32_t>(trans_phys & 0xFFFFFFFFULL));
            wr(REG_BASE2_HI, static_cast<uint32_t>((trans_phys >> 32) & 0xFFULL));
            wr(REG_BASE3_LO, static_cast<uint32_t>(slot_out_phys[slot] & 0xFFFFFFFFULL));
            wr(REG_BASE3_HI, static_cast<uint32_t>((slot_out_phys[slot] >> 32) & 0xFFULL));
        }
    }

    int run_pc_range_locked(int seg_id, uint32_t pc_s, uint32_t pc_e,
                            uint64_t& out_cycles, double& out_ms, int omp_t) {
        double t0 = now_ms();
        if (use_sim) {
            uint64_t c0 = sim->total_cycles;
            int rc = sim->run_segment(pc_s, pc_e, default_omp_threads());
            (void)omp_t;
            out_cycles += (sim->total_cycles - c0);
            out_ms += (now_ms() - t0);
            return rc;
        }
        wr(REG_CTRL, CTRL_CLR_TOT_CYC | CTRL_CLR_ERR);
        wr(REG_CMD_PC_RANGE, (pc_s & 0xFFFu) | ((pc_e & 0xFFFu) << 16));
        hw_mem_barrier();
        wr(REG_CTRL, CTRL_CMD_START);

        for (uint32_t i = 0; i < 200000000u; ++i) {
            uint32_t st = rd(REG_STATUS);
            if (st & (STAT_ERR_URAM_CONF | STAT_ERR_WDOG | STAT_ERR_AXI_RESP)) {
                int err_code = (st & STAT_ERR_URAM_CONF) ? -61 : ((st & STAT_ERR_WDOG) ? -62 : -63);
                std::fprintf(stderr, "[V3.0] exec_segment err(%d): seg=%d pc=[%u..%u] STATUS=0x%08x AXI_DBG=0x%08x\n",
                             err_code, seg_id, pc_s, pc_e, st, rd(REG_AXI_DBG));
                quiesce_and_soft_reset();
                out_ms += (now_ms() - t0);
                return err_code;
            }
            if ((st & STAT_CMD_DONE) && !(st & STAT_CMD_BUSY)) {
                out_cycles += static_cast<uint64_t>(rd(REG_TOTAL_CYCLES));
                out_ms += (now_ms() - t0);
                return 0;
            }
        }
        std::fprintf(stderr, "[V3.0] exec_segment timeout: seg=%d pc=[%u..%u] STATUS=0x%08x AXI_DBG=0x%08x\n",
                     seg_id, pc_s, pc_e, rd(REG_STATUS), rd(REG_AXI_DBG));
        quiesce_and_soft_reset();
        out_ms += (now_ms() - t0);
        return -64;
    }

    int exec_segment(int slot, int seg_id, uint64_t& out_cycles, double& out_ms, int omp_t,
                     uint64_t frame_seq = 0, double* out_wait_ms = nullptr, bool use_slices = false) {
        if (!program_loaded || seg_id < 0 || seg_id >= static_cast<int>(segs.size()) || !segs[seg_id].valid) {
            return -60;
        }
        // 4-tier priority: Decoder/Score (3) > LFM (2) > CCFM (1) > new-frame Backbone (0), oldest frame wins ties
        const bool uses_base2 = (seg_id == SEG_BACKBONE_ENCPROJ || seg_id == SEG_CCFM_ENC_VALPROJ);
        const int prio = (seg_id == SEG_BACKBONE_ENCPROJ) ? 0
                       : (seg_id == SEG_CCFM_ENC_VALPROJ) ? 1
                       : (seg_id <  SEG_CCFM_ENC_VALPROJ) ? 2 : 3;

        const V3SegRange* slice_ptr = &segs[seg_id];
        size_t n_slices = 1u;
        if (use_slices) {
            if (seg_id == SEG_BACKBONE_ENCPROJ && !bb_slices.empty()) {
                slice_ptr = bb_slices.data();
                n_slices  = bb_slices.size();
            } else if (seg_id == SEG_CCFM_ENC_VALPROJ && !ccfm_slices.empty()) {
                slice_ptr = ccfm_slices.data();
                n_slices  = ccfm_slices.size();
            }
        }

        double tw0 = now_ms();
        std::unique_lock<std::mutex> b2_lk(base2_mutex, std::defer_lock);
        if (uses_base2) b2_lk.lock();
        PlGateGuard lk(pl_gate, prio, frame_seq);
        if (out_wait_ms) *out_wait_ms += (now_ms() - tw0);
        bind_bases_locked(slot);

        for (size_t si = 0u; si < n_slices; ++si) {
            int rc = run_pc_range_locked(seg_id, slice_ptr[si].pc_start, slice_ptr[si].pc_end,
                                         out_cycles, out_ms, omp_t);
            if (rc != 0) return rc;
            if (si + 1u < n_slices) {
                double ty0 = now_ms();
                if (pl_gate.yield_if_higher(prio, frame_seq)) {
                    if (out_wait_ms) *out_wait_ms += (now_ms() - ty0);
                    bind_bases_locked(slot);
                }
            }
        }
        return 0;
    }

    // Real V3.0 u_cmd_bram Hardware Self-Test:
    // Uploads a tiny 4-cmd Din(BASE1) -> Dout(BASE3) + ArgMax20 verification program
    // to u_cmd_bram, executes it on the real instruction engine, checks bit-exact DDR
    // return, then restores the compiled model program (if any)!
    int run_self_test_v3() {
        PlGateGuard lk(pl_gate, 4, 0);
        if (!use_sim && rd(REG_IP_ID) != IP_ID_VAL) return -70;

        // Pattern: 64 bytes (4 beats) of known bytes in BASE1[0..63] -> URAM Pool0 -> BASE3[0..63]
        uint8_t pat[64];
        for (int i = 0; i < 64; ++i) pat[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
        std::memcpy(slot_in_virt[0], pat, 64u);
        std::memset(slot_out_virt[0], 0xAA, 64u);
        if (!use_sim) {
            dcache_clean_range(slot_in_virt[0], 64u);
            dcache_clean_inv_range(slot_out_virt[0], 64u);
        }

        // Tiny 3-cmd loopback program: DIN (4 px x 1 ch_blk = 4 beats) -> DOUT -> BARRIER(end_seg=1)
        V3Cmd256 test_cmds[3];
        test_cmds[0] = make_cmd_din(WAIT_ALL, 1u, 0u, 0u, PACK_RAW, false, false, false,
                                    4u, 4u, 0u, 4u, 1u, 2u, 1u, 0u, 1u);
        test_cmds[1] = make_cmd_dout(WAIT_DIN, 3u, 0u, 0u, false,
                                     4u, 4u, 0u, 4u, 1u, 2u, 1u, 4u);
        test_cmds[2] = make_cmd_barrier(WAIT_ALL, true);

        bind_bases_locked(0);
        int rc = upload_cmd_bram(test_cmds, 3u);
        if (rc != 0) return rc;

        if (use_sim) {
            rc = sim->run_segment(0u, 2u, 1);
        } else {
            wr(REG_CTRL, CTRL_CLR_ERR);
            wr(REG_CMD_PC_RANGE, (0u) | (2u << 16));
            hw_mem_barrier();
            wr(REG_CTRL, CTRL_CMD_START);
            rc = -71;
            for (uint32_t i = 0; i < 10000000u; ++i) {
                uint32_t st = rd(REG_STATUS);
                if (st & (STAT_ERR_URAM_CONF | STAT_ERR_WDOG | STAT_ERR_AXI_RESP)) {
                    quiesce_and_soft_reset();
                    rc = -72;
                    break;
                }
                if ((st & STAT_CMD_DONE) && !(st & STAT_CMD_BUSY)) {
                    rc = 0;
                    break;
                }
            }
            dcache_clean_inv_range(slot_out_virt[0], 64u);
        }

        int cmp = (rc == 0) ? ((std::memcmp(slot_out_virt[0], pat, 64u) == 0) ? 0 : -73) : rc;

        // Restore full compiled program if already compiled
        if (program_loaded && !prog_cmds.empty()) {
            int r2 = upload_cmd_bram(prog_cmds.data(), static_cast<uint32_t>(prog_cmds.size()));
            if (cmp == 0 && r2 != 0) cmp = r2;
        }
        return cmp;
    }
};

// =============================================================================
// NEON-Vectorized PS Kernels (LFM + Streaming FP32 enc_output.norm + Decoder)
// =============================================================================
static inline void neon_dequant_i8_to_f32(
    const int8_t* __restrict__ src, float scale, float* __restrict__ dst, int n, bool apply_relu = false
) {
    int i = 0;
#if defined(__aarch64__)
    if (apply_relu) {
        float32x4_t vzero = vdupq_n_f32(0.0f);
        for (; i + 16 <= n; i += 16) {
            int8x16_t s = vld1q_s8(src + i);
            int16x8_t v0 = vmovl_s8(vget_low_s8(s));
            int16x8_t v1 = vmovl_high_s8(s);
            vst1q_f32(dst + i +  0, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))),  scale), vzero));
            vst1q_f32(dst + i +  4, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v0)),           scale), vzero));
            vst1q_f32(dst + i +  8, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))),  scale), vzero));
            vst1q_f32(dst + i + 12, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v1)),           scale), vzero));
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            int8x16_t s = vld1q_s8(src + i);
            int16x8_t v0 = vmovl_s8(vget_low_s8(s));
            int16x8_t v1 = vmovl_high_s8(s);
            vst1q_f32(dst + i +  0, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))),  scale));
            vst1q_f32(dst + i +  4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v0)),           scale));
            vst1q_f32(dst + i +  8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))),  scale));
            vst1q_f32(dst + i + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v1)),           scale));
        }
    }
#endif
    for (; i < n; ++i) {
        float v = static_cast<float>(src[i]) * scale;
        if (apply_relu && v < 0.0f) v = 0.0f;
        dst[i] = v;
    }
}

static inline void neon_quant_f32_to_i8(const float* __restrict__ src, float inv_scale, int8_t* __restrict__ dst, int n) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vmin = vdupq_n_f32(-127.0f), vmax = vdupq_n_f32(127.0f);
    for (; i + 16 <= n; i += 16) {
        float32x4_t q0 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(src + i +  0), inv_scale), vmin), vmax);
        float32x4_t q1 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(src + i +  4), inv_scale), vmin), vmax);
        float32x4_t q2 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(src + i +  8), inv_scale), vmin), vmax);
        float32x4_t q3 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(src + i + 12), inv_scale), vmin), vmax);
        int16x8_t s01 = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(q0)), vmovn_s32(vcvtnq_s32_f32(q1)));
        int16x8_t s23 = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(q2)), vmovn_s32(vcvtnq_s32_f32(q3)));
        vst1q_s8(dst + i, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
    }
    for (; i + 8 <= n; i += 8) {
        float32x4_t q0 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(src + i),     inv_scale), vmin), vmax);
        float32x4_t q1 = vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(src + i + 4), inv_scale), vmin), vmax);
        vst1_s8(dst + i, vmovn_s16(vcombine_s16(vmovn_s32(vcvtnq_s32_f32(q0)), vmovn_s32(vcvtnq_s32_f32(q1)))));
    }
#endif
    for (; i < n; ++i) dst[i] = quant_sym_i8(src[i], inv_scale);
}

static inline void neon_resadd_i8_into_f32(const int8_t* __restrict__ src, float scale, float* __restrict__ acc, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        int8x16_t s = vld1q_s8(src + i);
        int16x8_t v0 = vmovl_s8(vget_low_s8(s));
        int16x8_t v1 = vmovl_high_s8(s);
        vst1q_f32(acc + i +  0, vfmaq_n_f32(vld1q_f32(acc + i +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))),  scale));
        vst1q_f32(acc + i +  4, vfmaq_n_f32(vld1q_f32(acc + i +  4), vcvtq_f32_s32(vmovl_high_s16(v0)),           scale));
        vst1q_f32(acc + i +  8, vfmaq_n_f32(vld1q_f32(acc + i +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))),  scale));
        vst1q_f32(acc + i + 12, vfmaq_n_f32(vld1q_f32(acc + i + 12), vcvtq_f32_s32(vmovl_high_s16(v1)),           scale));
    }
#endif
    for (; i < n; ++i) acc[i] += static_cast<float>(src[i]) * scale;
}

static inline void neon_mul_i8_quant_i8(
    const int8_t* __restrict__ a, const int8_t* __restrict__ b, float k_scale, int8_t* __restrict__ dst, int n
) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vmin = vdupq_n_f32(-127.0f), vmax = vdupq_n_f32(127.0f);
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i), vb = vld1q_s8(b + i);
        int16x8_t p0 = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t p1 = vmull_high_s8(va, vb);
        float32x4_t f0 = vminq_f32(vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(p0))),  k_scale), vmin), vmax);
        float32x4_t f1 = vminq_f32(vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(p0)),           k_scale), vmin), vmax);
        float32x4_t f2 = vminq_f32(vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(p1))),  k_scale), vmin), vmax);
        float32x4_t f3 = vminq_f32(vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(p1)),           k_scale), vmin), vmax);
        int16x8_t s01 = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(f0)), vmovn_s32(vcvtnq_s32_f32(f1)));
        int16x8_t s23 = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(f2)), vmovn_s32(vcvtnq_s32_f32(f3)));
        vst1q_s8(dst + i, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
    }
#endif
    for (; i < n; ++i) dst[i] = quant_sym_i8(static_cast<float>(static_cast<int>(a[i]) * static_cast<int>(b[i])), k_scale);
}

// Register-blocked 16-ch DW7x7 + exact NEON int64x2_t requant (100% 0-LSB bit-exact!)
static void run_dw7x7_i8_neon(
    const HwEngineCtx* ctx, int layer_id, const int8_t* __restrict__ inp, int8_t* __restrict__ dst_buf, int omp_t
) {
    (void)omp_t;
    const HwLayerMetaDesc& L = ctx->layers[layer_id];
    const int H = 20, W = 20, C = L.co;
    const int8_t*  w_raw = reinterpret_cast<const int8_t*>(ctx->wgt_virt + L.dw_w_off);
    const uint8_t* p_raw = ctx->wgt_virt + L.dw_p_off;
    alignas(16) int64_t c48[256], neg_sh[256];
    alignas(16) int32_t M32[256];
    uint8_t sh[256];
    for (int c = 0; c < C; ++c) {
        int64_t cr = 0; std::memcpy(&cr, p_raw + c * 16, 8); cr = (cr << 16) >> 16;
        int16_t mr = 0; std::memcpy(&mr, p_raw + c * 16 + 8, 2);
        c48[c] = cr;
        M32[c] = static_cast<int32_t>(mr);
        sh[c]  = p_raw[c * 16 + 10] & 0x1Fu;
        neg_sh[c] = -static_cast<int64_t>(sh[c]);
    }
    (void)neg_sh;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(omp_t) if(omp_t > 1)
    #endif
    for (int oy = 0; oy < H; ++oy) {
        const int yk0 = (oy < 3) ? (3 - oy) : 0;
        const int yk1 = (oy + 4 > H) ? (H + 3 - oy) : 7;
#if defined(__aarch64__)
        if ((C & 15) == 0) {
            const int32x4_t vmin32 = vdupq_n_s32(-127), vmax32 = vdupq_n_s32(127);
            auto req4 = [&](int32x4_t a, int off) -> int16x4_t {
                int64x2_t p0 = vmlal_s32(vld1q_s64(c48 + off),     vget_low_s32(a),  vld1_s32(M32 + off));
                int64x2_t p1 = vmlal_s32(vld1q_s64(c48 + off + 2), vget_high_s32(a), vld1_s32(M32 + off + 2));
                p0 = vshlq_s64(p0, vld1q_s64(neg_sh + off));
                p1 = vshlq_s64(p1, vld1q_s64(neg_sh + off + 2));
                int32x4_t q32 = vcombine_s32(vqmovn_s64(p0), vqmovn_s64(p1));
                q32 = vminq_s32(vmaxq_s32(q32, vmin32), vmax32);
                return vmovn_s32(q32);
            };
            alignas(16) int8_t w_blk[49 * 16];
            for (int c = 0; c < C; c += 16) {
                for (int k = 0; k < 49; ++k) {
                    vst1q_s8(w_blk + k * 16, vld1q_s8(w_raw + k * C + c));
                }
                for (int ox = 0; ox < W; ++ox) {
                    const int xk0 = (ox < 3) ? (3 - ox) : 0;
                    const int xk1 = (ox + 4 > W) ? (W + 3 - ox) : 7;
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                    int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                    for (int yk = yk0; yk < yk1; ++yk) {
                        const int8_t* xrow = inp + (oy + yk - 3) * W * C + c;
                        const int8_t* wrow = w_blk + yk * 7 * 16;
                        for (int xk = xk0; xk < xk1; ++xk) {
                            int8x16_t xv = vld1q_s8(xrow + (ox + xk - 3) * C);
                            int8x16_t wv = vld1q_s8(wrow + xk * 16);
                            int16x8_t p_lo = vmull_s8(vget_low_s8(xv), vget_low_s8(wv));
                            int16x8_t p_hi = vmull_high_s8(xv, wv);
                            a0 = vaddw_s16(a0, vget_low_s16(p_lo));
                            a1 = vaddw_high_s16(a1, p_lo);
                            a2 = vaddw_s16(a2, vget_low_s16(p_hi));
                            a3 = vaddw_high_s16(a3, p_hi);
                        }
                    }
                    int16x8_t s01 = vcombine_s16(req4(a0, c + 0), req4(a1, c + 4));
                    int16x8_t s23 = vcombine_s16(req4(a2, c + 8), req4(a3, c + 12));
                    vst1q_s8(dst_buf + (oy * W + ox) * C + c, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
                }
            }
            continue;
        }
#endif
        for (int ox = 0; ox < W; ++ox) {
            const int xk0 = (ox < 3) ? (3 - ox) : 0;
            const int xk1 = (ox + 4 > W) ? (W + 3 - ox) : 7;
            int32_t acc[256];
            std::memset(acc, 0, sizeof(acc));
            for (int yk = yk0; yk < yk1; ++yk) {
                for (int xk = xk0; xk < xk1; ++xk) {
                    const int8_t* xp = inp + ((oy + yk - 3) * W + (ox + xk - 3)) * C;
                    const int8_t* wp = w_raw + (yk * 7 + xk) * C;
                    for (int c = 0; c < C; ++c) acc[c] += static_cast<int32_t>(xp[c]) * static_cast<int32_t>(wp[c]);
                }
            }
            int8_t* op = dst_buf + (oy * W + ox) * C;
            for (int c = 0; c < C; ++c) {
                int64_t yq = (static_cast<int64_t>(acc[c]) * static_cast<int64_t>(M32[c]) + c48[c]) >> sh[c];
                if (yq > 127) yq = 127; else if (yq < -127) yq = -127;
                op[c] = static_cast<int8_t>(yq);
            }
        }
    }
}

// Single-row bit-exact FP32 LayerNorm (shared by ps_layernorm_f32 AND streaming enc_output.norm!)
static inline void layernorm_row_f32(
    const float* __restrict__ xr, const float* __restrict__ rr,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ yr, int dim, float eps,
    int8_t* __restrict__ qr = nullptr, float q_inv_s = 1.0f
) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const float* src2 = rr ? yr : xr;
    float sum = 0.0f;
    int c = 0;
#if defined(__aarch64__)
    float32x4_t vsum = vdupq_n_f32(0.0f);
    if (rr) {
        for (; c + 4 <= dim; c += 4) {
            float32x4_t v = vaddq_f32(vld1q_f32(xr + c), vld1q_f32(rr + c));
            vst1q_f32(yr + c, v);
            vsum = vaddq_f32(vsum, v);
        }
    } else {
        for (; c + 4 <= dim; c += 4) vsum = vaddq_f32(vsum, vld1q_f32(xr + c));
    }
    sum = vaddvq_f32(vsum);
#endif
    for (; c < dim; ++c) {
        float v = xr[c] + (rr ? rr[c] : 0.0f);
        if (rr) yr[c] = v;
        sum += v;
    }
    float mean = sum * inv_dim;
    float var_sum = 0.0f;
    c = 0;
#if defined(__aarch64__)
    float32x4_t vmean = vdupq_n_f32(mean), vvar = vdupq_n_f32(0.0f);
    for (; c + 4 <= dim; c += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(src2 + c), vmean);
        vvar = vfmaq_f32(vvar, d, d);
    }
    var_sum = vaddvq_f32(vvar);
#endif
    for (; c < dim; ++c) { float d = src2[c] - mean; var_sum += d * d; }
    float v_c = var_sum * inv_dim + eps;
    if (v_c < 1e-6f) v_c = 1e-6f;
    uint32_t vbits = 0; std::memcpy(&vbits, &v_c, 4);
    int log2_v = static_cast<int>((vbits >> 23) & 0xFFu) - 127;
    int k = (log2_v >= 0) ? (log2_v >> 1) : -((-log2_v + 1) >> 1);
    uint32_t mbits = static_cast<uint32_t>(static_cast<int>(vbits) - ((2 * k) << 23));
    float m = 0.0f; std::memcpy(&m, &mbits, 4);
    float y_m = (m >= 2.0f) ? 0.59f : 0.85f;
    y_m = y_m * (1.5f - 0.5f * m * y_m * y_m);
    y_m = y_m * (1.5f - 0.5f * m * y_m * y_m);
    y_m = y_m * (1.5f - 0.5f * m * y_m * y_m);
    uint32_t pbits = static_cast<uint32_t>(127 - k) << 23;
    float pow2_mk = 0.0f; std::memcpy(&pow2_mk, &pbits, 4);
    float inv_std = y_m * pow2_mk;
    c = 0;
#if defined(__aarch64__)
    float32x4_t vistd = vdupq_n_f32(inv_std);
    if (qr) {
        float32x4_t vmin = vdupq_n_f32(-127.0f), vmax = vdupq_n_f32(127.0f);
        for (; c + 8 <= dim; c += 8) {
            float32x4_t y0 = vfmaq_f32(vld1q_f32(beta + c),     vmulq_f32(vsubq_f32(vld1q_f32(src2 + c),     vmean), vistd), vld1q_f32(gamma + c));
            float32x4_t y1 = vfmaq_f32(vld1q_f32(beta + c + 4), vmulq_f32(vsubq_f32(vld1q_f32(src2 + c + 4), vmean), vistd), vld1q_f32(gamma + c + 4));
            if (yr) { vst1q_f32(yr + c, y0); vst1q_f32(yr + c + 4, y1); }
            float32x4_t q0 = vminq_f32(vmaxq_f32(vmulq_n_f32(y0, q_inv_s), vmin), vmax);
            float32x4_t q1 = vminq_f32(vmaxq_f32(vmulq_n_f32(y1, q_inv_s), vmin), vmax);
            vst1_s8(qr + c, vmovn_s16(vcombine_s16(vmovn_s32(vcvtnq_s32_f32(q0)), vmovn_s32(vcvtnq_s32_f32(q1)))));
        }
    } else if (yr) {
        for (; c + 4 <= dim; c += 4) {
            float32x4_t v = vsubq_f32(vld1q_f32(src2 + c), vmean);
            vst1q_f32(yr + c, vfmaq_f32(vld1q_f32(beta + c), vmulq_f32(v, vistd), vld1q_f32(gamma + c)));
        }
    }
#endif
    for (; c < dim; ++c) {
        float yv = (src2[c] - mean) * inv_std * gamma[c] + beta[c];
        if (yr) yr[c] = yv;
        if (qr) qr[c] = quant_sym_i8(yv, q_inv_s);
    }
}

static void ps_layernorm_f32_impl(
    const float* __restrict__ x, const float* __restrict__ res,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ out, int num_rows, int dim, float eps, int omp_t,
    int8_t* __restrict__ q_out = nullptr, float q_inv_s = 1.0f
) {
    (void)omp_t;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(omp_t) if(num_rows >= 512 && omp_t > 1)
    #endif
    for (int r = 0; r < num_rows; ++r) {
        layernorm_row_f32(
            x + static_cast<size_t>(r) * dim,
            res ? (res + static_cast<size_t>(r) * dim) : nullptr,
            gamma, beta,
            out ? (out + static_cast<size_t>(r) * dim) : nullptr,
            dim, eps,
            q_out ? (q_out + static_cast<size_t>(r) * dim) : nullptr,
            q_inv_s
        );
    }
}

// Helper: unpack one token t's 256 FP32 values from raw PE out_i16=1 tile-strip layout!
// Layout for tile ti (0..7), token t (0..n_tok_stride-1): 32 int16 at base + (ti*n_tok_stride + t)*32
//   [0..7]=c0..7, [8..15]=c16..23, [16..23]=c8..15, [24..31]=c24..31
static inline void unpack_out_i16_token(
    const int16_t* __restrict__ base, int n_tiles, int tok_stride, int tok_idx, int co,
    float out_scale, bool apply_relu, float* __restrict__ dst
) {
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int16_t* src = base + (static_cast<size_t>(ti) * tok_stride + tok_idx) * 32u;
        const int oc0 = ti * 32;
        const int rem = std::min(32, co - oc0);
        if (rem == 32) {
#if defined(__aarch64__)
            int16x8_t v0 = vld1q_s16(src + 0);
            int16x8_t v1 = vld1q_s16(src + 8);
            int16x8_t v2 = vld1q_s16(src + 16);
            int16x8_t v3 = vld1q_s16(src + 24);
            float32x4_t f0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))),  out_scale);
            float32x4_t f1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v0)),           out_scale);
            float32x4_t f2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2))),  out_scale);
            float32x4_t f3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v2)),           out_scale);
            float32x4_t f4 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))),  out_scale);
            float32x4_t f5 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v1)),           out_scale);
            float32x4_t f6 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3))),  out_scale);
            float32x4_t f7 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v3)),           out_scale);
            if (apply_relu) {
                float32x4_t vz = vdupq_n_f32(0.0f);
                f0 = vmaxq_f32(f0, vz); f1 = vmaxq_f32(f1, vz);
                f2 = vmaxq_f32(f2, vz); f3 = vmaxq_f32(f3, vz);
                f4 = vmaxq_f32(f4, vz); f5 = vmaxq_f32(f5, vz);
                f6 = vmaxq_f32(f6, vz); f7 = vmaxq_f32(f7, vz);
            }
            vst1q_f32(dst + oc0 +  0, f0); vst1q_f32(dst + oc0 +  4, f1);
            vst1q_f32(dst + oc0 +  8, f2); vst1q_f32(dst + oc0 + 12, f3);
            vst1q_f32(dst + oc0 + 16, f4); vst1q_f32(dst + oc0 + 20, f5);
            vst1q_f32(dst + oc0 + 24, f6); vst1q_f32(dst + oc0 + 28, f7);
#else
            for (int k = 0; k < 8; ++k) {
                float a = static_cast<float>(src[0  + k]) * out_scale;
                float b = static_cast<float>(src[16 + k]) * out_scale;
                float c = static_cast<float>(src[8  + k]) * out_scale;
                float d = static_cast<float>(src[24 + k]) * out_scale;
                if (apply_relu) {
                    if (a < 0.0f) a = 0.0f;
                    if (b < 0.0f) b = 0.0f;
                    if (c < 0.0f) c = 0.0f;
                    if (d < 0.0f) d = 0.0f;
                }
                dst[oc0 + 0 + k] = a; dst[oc0 + 8 + k] = b; dst[oc0 + 16 + k] = c; dst[oc0 + 24 + k] = d;
            }
#endif
        } else {
            for (int c = 0; c < rem; ++c) {
                int s_idx = (c < 8) ? c : ((c < 16) ? (16 + (c - 8)) : ((c < 24) ? (8 + (c - 16)) : (24 + (c - 24))));
                float v = static_cast<float>(src[s_idx]) * out_scale;
                if (apply_relu && v < 0.0f) v = 0.0f;
                dst[oc0 + c] = v;
            }
        }
    }
}

// Tile-outer sequential unpack for Decoder batch (100% contiguous src reads + vectorized ReLU!)
static inline void unpack_out_i16_batch(
    const int16_t* __restrict__ base, int n_tiles, int tok_stride, int n_tokens, int co,
    float out_scale, bool apply_relu, float* __restrict__ dst
) {
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int16_t* tile_src = base + static_cast<size_t>(ti) * tok_stride * 32u;
        const int oc0 = ti * 32;
        const int rem = std::min(32, co - oc0);
        if (rem == 32) {
#if defined(__aarch64__)
            if (apply_relu) {
                float32x4_t vz = vdupq_n_f32(0.0f);
                for (int q = 0; q < n_tokens; ++q) {
                    const int16_t* src = tile_src + static_cast<size_t>(q) * 32u;
                    float* dq = dst + static_cast<size_t>(q) * co + oc0;
                    int16x8_t v0 = vld1q_s16(src + 0), v1 = vld1q_s16(src + 8);
                    int16x8_t v2 = vld1q_s16(src + 16), v3 = vld1q_s16(src + 24);
                    vst1q_f32(dq +  0, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))), out_scale), vz));
                    vst1q_f32(dq +  4, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v0)),          out_scale), vz));
                    vst1q_f32(dq +  8, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2))), out_scale), vz));
                    vst1q_f32(dq + 12, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v2)),          out_scale), vz));
                    vst1q_f32(dq + 16, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))), out_scale), vz));
                    vst1q_f32(dq + 20, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v1)),          out_scale), vz));
                    vst1q_f32(dq + 24, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3))), out_scale), vz));
                    vst1q_f32(dq + 28, vmaxq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v3)),          out_scale), vz));
                }
            } else {
                for (int q = 0; q < n_tokens; ++q) {
                    const int16_t* src = tile_src + static_cast<size_t>(q) * 32u;
                    float* dq = dst + static_cast<size_t>(q) * co + oc0;
                    int16x8_t v0 = vld1q_s16(src + 0), v1 = vld1q_s16(src + 8);
                    int16x8_t v2 = vld1q_s16(src + 16), v3 = vld1q_s16(src + 24);
                    vst1q_f32(dq +  0, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))), out_scale));
                    vst1q_f32(dq +  4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v0)),          out_scale));
                    vst1q_f32(dq +  8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2))), out_scale));
                    vst1q_f32(dq + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v2)),          out_scale));
                    vst1q_f32(dq + 16, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))), out_scale));
                    vst1q_f32(dq + 20, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v1)),          out_scale));
                    vst1q_f32(dq + 24, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3))), out_scale));
                    vst1q_f32(dq + 28, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v3)),          out_scale));
                }
            }
#else
            for (int q = 0; q < n_tokens; ++q) {
                const int16_t* src = tile_src + static_cast<size_t>(q) * 32u;
                float* dq = dst + static_cast<size_t>(q) * co + oc0;
                for (int k = 0; k < 8; ++k) {
                    float a = static_cast<float>(src[0  + k]) * out_scale;
                    float b = static_cast<float>(src[16 + k]) * out_scale;
                    float c = static_cast<float>(src[8  + k]) * out_scale;
                    float d = static_cast<float>(src[24 + k]) * out_scale;
                    if (apply_relu) {
                        if (a < 0.0f) a = 0.0f;
                        if (b < 0.0f) b = 0.0f;
                        if (c < 0.0f) c = 0.0f;
                        if (d < 0.0f) d = 0.0f;
                    }
                    dq[0 + k] = a; dq[8 + k] = b; dq[16 + k] = c; dq[24 + k] = d;
                }
            }
#endif
        } else {
            for (int q = 0; q < n_tokens; ++q) {
                const int16_t* src = tile_src + static_cast<size_t>(q) * 32u;
                float* dq = dst + static_cast<size_t>(q) * co + oc0;
                for (int c = 0; c < rem; ++c) {
                    int s_idx = (c < 8) ? c : ((c < 16) ? (16 + (c - 8)) : ((c < 24) ? (8 + (c - 16)) : (24 + (c - 24))));
                    float v = static_cast<float>(src[s_idx]) * out_scale;
                    if (apply_relu && v < 0.0f) v = 0.0f;
                    dq[c] = v;
                }
            }
        }
    }
}

// Fused bit-exact unpack (8 tiles x 32 int16) + FP32 LayerNorm(256) + INT8 quant (skips Pass-1 reload!)
static inline void fused_enc_norm_token_256(
    const int16_t* __restrict__ ep_i16, int tok_stride, int tok_idx, float out_scale,
    const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
    int8_t* __restrict__ qr, float q_inv_s
) {
    alignas(16) float x_tok[256];
#if defined(__aarch64__)
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int ti = 0; ti < 8; ++ti) {
        const int16_t* src = ep_i16 + (static_cast<size_t>(ti) * tok_stride + tok_idx) * 32u;
        float* d = x_tok + ti * 32;
        int16x8_t v0 = vld1q_s16(src + 0), v1 = vld1q_s16(src + 8);
        int16x8_t v2 = vld1q_s16(src + 16), v3 = vld1q_s16(src + 24);
        float32x4_t f0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))), out_scale);
        float32x4_t f1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v0)),          out_scale);
        float32x4_t f2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2))), out_scale);
        float32x4_t f3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v2)),          out_scale);
        float32x4_t f4 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))), out_scale);
        float32x4_t f5 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v1)),          out_scale);
        float32x4_t f6 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3))), out_scale);
        float32x4_t f7 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v3)),          out_scale);
        vst1q_f32(d +  0, f0); vst1q_f32(d +  4, f1);
        vst1q_f32(d +  8, f2); vst1q_f32(d + 12, f3);
        vst1q_f32(d + 16, f4); vst1q_f32(d + 20, f5);
        vst1q_f32(d + 24, f6); vst1q_f32(d + 28, f7);
        vsum = vaddq_f32(vsum, f0); vsum = vaddq_f32(vsum, f1);
        vsum = vaddq_f32(vsum, f2); vsum = vaddq_f32(vsum, f3);
        vsum = vaddq_f32(vsum, f4); vsum = vaddq_f32(vsum, f5);
        vsum = vaddq_f32(vsum, f6); vsum = vaddq_f32(vsum, f7);
    }
    const float inv_dim = 1.0f / 256.0f;
    const float mean = vaddvq_f32(vsum) * inv_dim;
    float32x4_t vmean = vdupq_n_f32(mean), vvar = vdupq_n_f32(0.0f);
    for (int c = 0; c < 256; c += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x_tok + c +  0), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x_tok + c +  4), vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(x_tok + c +  8), vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(x_tok + c + 12), vmean);
        vvar = vfmaq_f32(vvar, d0, d0);
        vvar = vfmaq_f32(vvar, d1, d1);
        vvar = vfmaq_f32(vvar, d2, d2);
        vvar = vfmaq_f32(vvar, d3, d3);
    }
    float v_c = vaddvq_f32(vvar) * inv_dim + eps;
    if (v_c < 1e-6f) v_c = 1e-6f;
    uint32_t vbits = 0; std::memcpy(&vbits, &v_c, 4);
    int log2_v = static_cast<int>((vbits >> 23) & 0xFFu) - 127;
    int k = (log2_v >= 0) ? (log2_v >> 1) : -((-log2_v + 1) >> 1);
    uint32_t mbits = static_cast<uint32_t>(static_cast<int>(vbits) - ((2 * k) << 23));
    float m = 0.0f; std::memcpy(&m, &mbits, 4);
    float y_m = (m >= 2.0f) ? 0.59f : 0.85f;
    y_m = y_m * (1.5f - 0.5f * m * y_m * y_m);
    y_m = y_m * (1.5f - 0.5f * m * y_m * y_m);
    y_m = y_m * (1.5f - 0.5f * m * y_m * y_m);
    uint32_t pbits = static_cast<uint32_t>(127 - k) << 23;
    float pow2_mk = 0.0f; std::memcpy(&pow2_mk, &pbits, 4);
    const float inv_std = y_m * pow2_mk;
    float32x4_t vistd = vdupq_n_f32(inv_std);
    float32x4_t vmin = vdupq_n_f32(-127.0f), vmax = vdupq_n_f32(127.0f);
    for (int c = 0; c < 256; c += 16) {
        float32x4_t y0 = vfmaq_f32(vld1q_f32(beta + c +  0), vmulq_f32(vsubq_f32(vld1q_f32(x_tok + c +  0), vmean), vistd), vld1q_f32(gamma + c +  0));
        float32x4_t y1 = vfmaq_f32(vld1q_f32(beta + c +  4), vmulq_f32(vsubq_f32(vld1q_f32(x_tok + c +  4), vmean), vistd), vld1q_f32(gamma + c +  4));
        float32x4_t y2 = vfmaq_f32(vld1q_f32(beta + c +  8), vmulq_f32(vsubq_f32(vld1q_f32(x_tok + c +  8), vmean), vistd), vld1q_f32(gamma + c +  8));
        float32x4_t y3 = vfmaq_f32(vld1q_f32(beta + c + 12), vmulq_f32(vsubq_f32(vld1q_f32(x_tok + c + 12), vmean), vistd), vld1q_f32(gamma + c + 12));
        float32x4_t q0 = vminq_f32(vmaxq_f32(vmulq_n_f32(y0, q_inv_s), vmin), vmax);
        float32x4_t q1 = vminq_f32(vmaxq_f32(vmulq_n_f32(y1, q_inv_s), vmin), vmax);
        float32x4_t q2 = vminq_f32(vmaxq_f32(vmulq_n_f32(y2, q_inv_s), vmin), vmax);
        float32x4_t q3 = vminq_f32(vmaxq_f32(vmulq_n_f32(y3, q_inv_s), vmin), vmax);
        int16x8_t s01 = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(q0)), vmovn_s32(vcvtnq_s32_f32(q1)));
        int16x8_t s23 = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(q2)), vmovn_s32(vcvtnq_s32_f32(q3)));
        vst1q_s8(qr + c, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
    }
#else
    unpack_out_i16_token(ep_i16, 8, tok_stride, tok_idx, 256, out_scale, false, x_tok);
    layernorm_row_f32(x_tok, nullptr, gamma, beta, nullptr, 256, eps, qr, q_inv_s);
#endif
}

static void ps_base2_softmax_f32_impl(const float* __restrict__ in, float* __restrict__ out, int num_rows, int seq_len, int omp_t) {
    (void)omp_t;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(omp_t) if(num_rows >= 256 && omp_t > 1)
    #endif
    for (int r = 0; r < num_rows; ++r) {
        const float* xr = in + static_cast<size_t>(r) * seq_len;
        float* yr = out + static_cast<size_t>(r) * seq_len;
#if defined(__aarch64__)
        if (seq_len == 12) {
            float32x4_t x0 = vld1q_f32(xr + 0), x1 = vld1q_f32(xr + 4), x2 = vld1q_f32(xr + 8);
            float xmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(x0, x1), x2));
            float32x4_t vxm = vdupq_n_f32(xmax);
            float32x4_t e0 = fast_base2_exp_x4(vsubq_f32(x0, vxm));
            float32x4_t e1 = fast_base2_exp_x4(vsubq_f32(x1, vxm));
            float32x4_t e2 = fast_base2_exp_x4(vsubq_f32(x2, vxm));
            float sum = vaddvq_f32(vaddq_f32(vaddq_f32(e0, e1), e2));
            float inv_sum = 1.0f / (sum + 1e-6f);
            vst1q_f32(yr + 0, vmulq_n_f32(e0, inv_sum));
            vst1q_f32(yr + 4, vmulq_n_f32(e1, inv_sum));
            vst1q_f32(yr + 8, vmulq_n_f32(e2, inv_sum));
            continue;
        }
#endif
        float xmax = xr[0];
        for (int i = 1; i < seq_len; ++i) if (xr[i] > xmax) xmax = xr[i];
        float sum = 0.0f;
        for (int i = 0; i < seq_len; ++i) { float ev = fast_base2_exp(xr[i] - xmax); yr[i] = ev; sum += ev; }
        float inv_sum = 1.0f / (sum + 1e-6f);
        for (int i = 0; i < seq_len; ++i) yr[i] *= inv_sum;
    }
}

static void ps_topk_select_f32_impl(
    const float* __restrict__ logits, const uint8_t* __restrict__ valid_mask,
    int num_tokens, int num_classes, int k_sel,
    int32_t* __restrict__ out_indices, int32_t* __restrict__ out_classes, float* __restrict__ out_scores, int omp_t
) {
    (void)omp_t;
    struct Entry { float score; int32_t idx; int32_t cls; };
    std::vector<Entry> items(num_tokens);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(omp_t) if(num_tokens >= 1024 && omp_t > 1)
    #endif
    for (int t = 0; t < num_tokens; ++t) {
        if (valid_mask && valid_mask[t] == 0) { items[t] = {-1e30f, t, 0}; continue; }
        const float* row = logits + static_cast<size_t>(t) * num_classes;
        float best = row[0]; int32_t best_c = 0;
        for (int c = 1; c < num_classes; ++c) if (row[c] > best) { best = row[c]; best_c = c; }
        items[t] = {best, t, best_c};
    }
    int k = std::min(k_sel, num_tokens);
    std::partial_sort(items.begin(), items.begin() + k, items.end(),
                      [](const Entry& a, const Entry& b) { return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx); });
    for (int i = 0; i < k; ++i) { out_indices[i] = items[i].idx; out_classes[i] = items[i].cls; out_scores[i] = items[i].score; }
}

static void ps_discrete_ms_deform_attn_f32_impl(
    const float* __restrict__ value, const float* __restrict__ sampling_locs,
    const float* __restrict__ attn_weights, float* __restrict__ out,
    int num_queries, int num_heads, int head_dim, int omp_t
) {
    (void)omp_t;
    static constexpr int LVL_W[3] = {80, 40, 20}, LVL_H[3] = {80, 40, 20}, LVL_BASE[3] = {0, 6400, 8000};
    const int d_model = num_heads * head_dim;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(omp_t) if(num_queries >= 32 && omp_t > 1)
    #endif
    for (int q = 0; q < num_queries; ++q) {
        for (int h = 0; h < num_heads; ++h) {
            float* dst = out + static_cast<size_t>(q) * d_model + h * head_dim;
            std::memset(dst, 0, sizeof(float) * head_dim);
            for (int lvl = 0; lvl < 3; ++lvl) {
                const int W = LVL_W[lvl], H = LVL_H[lvl], base = LVL_BASE[lvl];
                for (int pt = 0; pt < 4; ++pt) {
                    int w_idx = ((q * num_heads + h) * 3 + lvl) * 4 + pt;
                    float wgt = attn_weights[w_idx];
                    int ix = static_cast<int>(sampling_locs[w_idx * 2 + 0] * static_cast<float>(W) + 0.5f);
                    int iy = static_cast<int>(sampling_locs[w_idx * 2 + 1] * static_cast<float>(H) + 0.5f);
                    if (ix < 0) ix = 0; else if (ix >= W) ix = W - 1;
                    if (iy < 0) iy = 0; else if (iy >= H) iy = H - 1;
                    const float* vp = value + (static_cast<size_t>(base + iy * W + ix) * num_heads + h) * head_dim;
                    int d = 0;
#if defined(__aarch64__)
                    for (; d + 4 <= head_dim; d += 4) vst1q_f32(dst + d, vfmaq_n_f32(vld1q_f32(dst + d), vld1q_f32(vp + d), wgt));
#endif
                    for (; d < head_dim; ++d) dst[d] += wgt * vp[d];
                }
            }
        }
    }
}

// Register-resident 32-dim NEON DeformAttn (keeps o0..o7 in registers across all 12 points!)
static void ps_discrete_ms_deform_attn_i8_impl(
    const int8_t* __restrict__ value_i8, float val_scale,
    const float* __restrict__ sampling_locs, const float* __restrict__ attn_weights,
    float* __restrict__ out, int num_queries, int num_heads, int head_dim, int omp_t
) {
    (void)omp_t;
    static constexpr int LVL_W[3] = {80, 40, 20}, LVL_H[3] = {80, 40, 20}, LVL_BASE[3] = {0, 6400, 8000};
    const int d_model = num_heads * head_dim;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(omp_t) if(num_queries >= 32 && omp_t > 1)
    #endif
    for (int q = 0; q < num_queries; ++q) {
        for (int h = 0; h < num_heads; ++h) {
            float* dst = out + static_cast<size_t>(q) * d_model + h * head_dim;
#if defined(__aarch64__)
            if (head_dim == 32) {
                float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f);
                float32x4_t o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
                float32x4_t o4 = vdupq_n_f32(0.0f), o5 = vdupq_n_f32(0.0f);
                float32x4_t o6 = vdupq_n_f32(0.0f), o7 = vdupq_n_f32(0.0f);
                const int base_w = (q * num_heads + h) * 12;
                for (int lvl = 0; lvl < 3; ++lvl) {
                    const int W = LVL_W[lvl], H = LVL_H[lvl], base = LVL_BASE[lvl];
                    const float fW = static_cast<float>(W), fH = static_cast<float>(H);
                    for (int pt = 0; pt < 4; ++pt) {
                        const int w_idx = base_w + lvl * 4 + pt;
                        const float wgt = attn_weights[w_idx] * val_scale;
                        int ix = static_cast<int>(sampling_locs[w_idx * 2 + 0] * fW + 0.5f);
                        int iy = static_cast<int>(sampling_locs[w_idx * 2 + 1] * fH + 0.5f);
                        if (ix < 0) ix = 0; else if (ix >= W) ix = W - 1;
                        if (iy < 0) iy = 0; else if (iy >= H) iy = H - 1;
                        const int8_t* vp = value_i8 + (static_cast<size_t>(base + iy * W + ix) * num_heads + h) * 32u;
                        int8x16_t lo16 = vld1q_s8(vp);
                        int8x16_t hi16 = vld1q_s8(vp + 16);
                        int16x8_t a01 = vmovl_s8(vget_low_s8(lo16)), a23 = vmovl_high_s8(lo16);
                        int16x8_t a45 = vmovl_s8(vget_low_s8(hi16)), a67 = vmovl_high_s8(hi16);
                        o0 = vfmaq_n_f32(o0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a01))), wgt);
                        o1 = vfmaq_n_f32(o1, vcvtq_f32_s32(vmovl_high_s16(a01)),          wgt);
                        o2 = vfmaq_n_f32(o2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a23))), wgt);
                        o3 = vfmaq_n_f32(o3, vcvtq_f32_s32(vmovl_high_s16(a23)),          wgt);
                        o4 = vfmaq_n_f32(o4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a45))), wgt);
                        o5 = vfmaq_n_f32(o5, vcvtq_f32_s32(vmovl_high_s16(a45)),          wgt);
                        o6 = vfmaq_n_f32(o6, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a67))), wgt);
                        o7 = vfmaq_n_f32(o7, vcvtq_f32_s32(vmovl_high_s16(a67)),          wgt);
                    }
                }
                vst1q_f32(dst +  0, o0); vst1q_f32(dst +  4, o1);
                vst1q_f32(dst +  8, o2); vst1q_f32(dst + 12, o3);
                vst1q_f32(dst + 16, o4); vst1q_f32(dst + 20, o5);
                vst1q_f32(dst + 24, o6); vst1q_f32(dst + 28, o7);
                continue;
            }
#endif
            std::memset(dst, 0, sizeof(float) * head_dim);
            for (int lvl = 0; lvl < 3; ++lvl) {
                const int W = LVL_W[lvl], H = LVL_H[lvl], base = LVL_BASE[lvl];
                for (int pt = 0; pt < 4; ++pt) {
                    int w_idx = ((q * num_heads + h) * 3 + lvl) * 4 + pt;
                    float wgt = attn_weights[w_idx] * val_scale;
                    int ix = static_cast<int>(sampling_locs[w_idx * 2 + 0] * static_cast<float>(W) + 0.5f);
                    int iy = static_cast<int>(sampling_locs[w_idx * 2 + 1] * static_cast<float>(H) + 0.5f);
                    if (ix < 0) ix = 0; else if (ix >= W) ix = W - 1;
                    if (iy < 0) iy = 0; else if (iy >= H) iy = H - 1;
                    const int8_t* vp = value_i8 + (static_cast<size_t>(base + iy * W + ix) * num_heads + h) * head_dim;
                    for (int d = 0; d < head_dim; ++d) dst[d] += wgt * static_cast<float>(vp[d]);
                }
            }
        }
    }
}

// L1-resident, 4-key tiled Q*K^T + NEON fast_base2_exp_x4 + lane-FMA P*V (100% bit-exact!)
static void ps_mha_qk_pv_f32_impl(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int num_queries, int num_heads, int head_dim, int omp_t
) {
    (void)omp_t;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int d_model = num_heads * head_dim;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(omp_t) if(omp_t > 1)
    #endif
    for (int h = 0; h < num_heads; ++h) {
#if defined(__aarch64__)
        if (head_dim == 32 && num_queries <= 128) {
            // 4-Query Tiled L1-Resident MHA:
            //   - Reuses shared 12.8KB kv[] (kh first, vh second -> ZERO kh/vh L1D eviction on 32KB A53 L1D!)
            //   - 4 queries share every k[j]/v[j] load (4x fewer NEON loads + 4 independent FMA chains)
            //   - Defers inv_sum scaling to final O[i..i+3] (saves 200 vec loads/stores per 4-query block!)
            alignas(16) float kv[128 * 32];
            alignas(16) float P_all[128 * 128];
            alignas(16) float inv_all[128];

            // Phase 1: Pack K_h -> kv[0..num_queries*32-1] (12.8 KB L1-resident)
            for (int j = 0; j < num_queries; ++j) {
                const float* ks = k + j * d_model + h * 32;
                float* kd = kv + j * 32;
                vst1q_f32(kd +  0, vld1q_f32(ks +  0)); vst1q_f32(kd +  4, vld1q_f32(ks +  4));
                vst1q_f32(kd +  8, vld1q_f32(ks +  8)); vst1q_f32(kd + 12, vld1q_f32(ks + 12));
                vst1q_f32(kd + 16, vld1q_f32(ks + 16)); vst1q_f32(kd + 20, vld1q_f32(ks + 20));
                vst1q_f32(kd + 24, vld1q_f32(ks + 24)); vst1q_f32(kd + 28, vld1q_f32(ks + 28));
            }

            // Phase 2: 4-Query Tiled Q * K^T + 4-Query Base-2 Softmax (AoS [j*4 + 0..3] layout -> zero transpose for P*V!)
            int i = 0;
            for (; i + 4 <= num_queries; i += 4) {
                float* sc4 = P_all + static_cast<size_t>(i) * static_cast<size_t>(num_queries);
                const float* qp0 = q + (i + 0) * d_model + h * 32;
                const float* qp1 = q + (i + 1) * d_model + h * 32;
                const float* qp2 = q + (i + 2) * d_model + h * 32;
                const float* qp3 = q + (i + 3) * d_model + h * 32;

                // Half 1 (d = 0..15): 16 Q regs + 4 K regs -> 4 FMAs per K load!
                {
                    float32x4_t q00 = vld1q_f32(qp0 +  0), q01 = vld1q_f32(qp0 +  4), q02 = vld1q_f32(qp0 +  8), q03 = vld1q_f32(qp0 + 12);
                    float32x4_t q10 = vld1q_f32(qp1 +  0), q11 = vld1q_f32(qp1 +  4), q12 = vld1q_f32(qp1 +  8), q13 = vld1q_f32(qp1 + 12);
                    float32x4_t q20 = vld1q_f32(qp2 +  0), q21 = vld1q_f32(qp2 +  4), q22 = vld1q_f32(qp2 +  8), q23 = vld1q_f32(qp2 + 12);
                    float32x4_t q30 = vld1q_f32(qp3 +  0), q31 = vld1q_f32(qp3 +  4), q32 = vld1q_f32(qp3 +  8), q33 = vld1q_f32(qp3 + 12);
                    for (int j = 0; j < num_queries; ++j) {
                        const float* kj = kv + j * 32;
                        float32x4_t k0 = vld1q_f32(kj +  0), k1 = vld1q_f32(kj +  4);
                        float32x4_t k2 = vld1q_f32(kj +  8), k3 = vld1q_f32(kj + 12);
                        float32x4_t t0 = vaddq_f32(vfmaq_f32(vmulq_f32(q00, k0), q02, k2), vfmaq_f32(vmulq_f32(q01, k1), q03, k3));
                        float32x4_t t1 = vaddq_f32(vfmaq_f32(vmulq_f32(q10, k0), q12, k2), vfmaq_f32(vmulq_f32(q11, k1), q13, k3));
                        float32x4_t t2 = vaddq_f32(vfmaq_f32(vmulq_f32(q20, k0), q22, k2), vfmaq_f32(vmulq_f32(q21, k1), q23, k3));
                        float32x4_t t3 = vaddq_f32(vfmaq_f32(vmulq_f32(q30, k0), q32, k2), vfmaq_f32(vmulq_f32(q31, k1), q33, k3));
                        vst1q_f32(sc4 + j * 4, vpaddq_f32(vpaddq_f32(t0, t1), vpaddq_f32(t2, t3)));
                    }
                }
                // Half 2 (d = 16..31) + scale + running max across all 4 queries
                float32x4_t vmax4 = vdupq_n_f32(-1e30f);
                {
                    float32x4_t q04 = vld1q_f32(qp0 + 16), q05 = vld1q_f32(qp0 + 20), q06 = vld1q_f32(qp0 + 24), q07 = vld1q_f32(qp0 + 28);
                    float32x4_t q14 = vld1q_f32(qp1 + 16), q15 = vld1q_f32(qp1 + 20), q16 = vld1q_f32(qp1 + 24), q17 = vld1q_f32(qp1 + 28);
                    float32x4_t q24 = vld1q_f32(qp2 + 16), q25 = vld1q_f32(qp2 + 20), q26 = vld1q_f32(qp2 + 24), q27 = vld1q_f32(qp2 + 28);
                    float32x4_t q34 = vld1q_f32(qp3 + 16), q35 = vld1q_f32(qp3 + 20), q36 = vld1q_f32(qp3 + 24), q37 = vld1q_f32(qp3 + 28);
                    for (int j = 0; j < num_queries; ++j) {
                        const float* kj = kv + j * 32 + 16;
                        float32x4_t k4 = vld1q_f32(kj +  0), k5 = vld1q_f32(kj +  4);
                        float32x4_t k6 = vld1q_f32(kj +  8), k7 = vld1q_f32(kj + 12);
                        float32x4_t t0 = vaddq_f32(vfmaq_f32(vmulq_f32(q04, k4), q06, k6), vfmaq_f32(vmulq_f32(q05, k5), q07, k7));
                        float32x4_t t1 = vaddq_f32(vfmaq_f32(vmulq_f32(q14, k4), q16, k6), vfmaq_f32(vmulq_f32(q15, k5), q17, k7));
                        float32x4_t t2 = vaddq_f32(vfmaq_f32(vmulq_f32(q24, k4), q26, k6), vfmaq_f32(vmulq_f32(q25, k5), q27, k7));
                        float32x4_t t3 = vaddq_f32(vfmaq_f32(vmulq_f32(q34, k4), q36, k6), vfmaq_f32(vmulq_f32(q35, k5), q37, k7));
                        float32x4_t hi4 = vpaddq_f32(vpaddq_f32(t0, t1), vpaddq_f32(t2, t3));
                        float32x4_t s4 = vmulq_n_f32(vaddq_f32(vld1q_f32(sc4 + j * 4), hi4), inv_sqrt_d);
                        vst1q_f32(sc4 + j * 4, s4);
                        vmax4 = vmaxq_f32(vmax4, s4);
                    }
                }
                // 4-Query parallel base-2 exp & sum (deferred inv_sum normalization at end of P*V!)
                float32x4_t vsum4 = vdupq_n_f32(0.0f);
                for (int j = 0; j < num_queries; ++j) {
                    float32x4_t e4 = fast_base2_exp_x4(vsubq_f32(vld1q_f32(sc4 + j * 4), vmax4));
                    vst1q_f32(sc4 + j * 4, e4);
                    vsum4 = vaddq_f32(vsum4, e4);
                }
                float32x4_t vinv4 = vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vsum4, vdupq_n_f32(1e-6f)));
                vst1q_f32(inv_all + i, vinv4);
            }
            for (; i < num_queries; ++i) {
                float* sc = P_all + static_cast<size_t>(i) * static_cast<size_t>(num_queries);
                const float* qi = q + i * d_model + h * 32;
                float32x4_t q0 = vld1q_f32(qi +  0), q1 = vld1q_f32(qi +  4), q2 = vld1q_f32(qi +  8), q3 = vld1q_f32(qi + 12);
                float32x4_t q4 = vld1q_f32(qi + 16), q5 = vld1q_f32(qi + 20), q6 = vld1q_f32(qi + 24), q7 = vld1q_f32(qi + 28);
                float xmax = -1e30f;
                for (int j = 0; j < num_queries; ++j) {
                    const float* kj = kv + j * 32;
                    float32x4_t a = vfmaq_f32(vmulq_f32(q0, vld1q_f32(kj +  0)), q2, vld1q_f32(kj +  8));
                    float32x4_t b = vfmaq_f32(vmulq_f32(q1, vld1q_f32(kj +  4)), q3, vld1q_f32(kj + 12));
                    float32x4_t c = vfmaq_f32(vmulq_f32(q4, vld1q_f32(kj + 16)), q6, vld1q_f32(kj + 24));
                    float32x4_t d = vfmaq_f32(vmulq_f32(q5, vld1q_f32(kj + 20)), q7, vld1q_f32(kj + 28));
                    float s = (vaddvq_f32(vaddq_f32(a, b)) + vaddvq_f32(vaddq_f32(c, d))) * inv_sqrt_d;
                    sc[j] = s; if (s > xmax) xmax = s;
                }
                float sum = 0.0f;
                for (int j = 0; j < num_queries; ++j) { float ev = fast_base2_exp(sc[j] - xmax); sc[j] = ev; sum += ev; }
                inv_all[i] = 1.0f / (sum + 1e-6f);
            }

            // Phase 3: Overwrite kv[] with V_h (12.8 KB L1-resident; K_h is dead -> zero cache conflict!)
            for (int j = 0; j < num_queries; ++j) {
                const float* vs = v + j * d_model + h * 32;
                float* vd = kv + j * 32;
                vst1q_f32(vd +  0, vld1q_f32(vs +  0)); vst1q_f32(vd +  4, vld1q_f32(vs +  4));
                vst1q_f32(vd +  8, vld1q_f32(vs +  8)); vst1q_f32(vd + 12, vld1q_f32(vs + 12));
                vst1q_f32(vd + 16, vld1q_f32(vs + 16)); vst1q_f32(vd + 20, vld1q_f32(vs + 20));
                vst1q_f32(vd + 24, vld1q_f32(vs + 24)); vst1q_f32(vd + 28, vld1q_f32(vs + 28));
            }

            // Phase 4: 4-Query Tiled P * V (21 NEON regs, 3.2 FMAs/load, zero spills!)
            i = 0;
            for (; i + 4 <= num_queries; i += 4) {
                const float* sc4 = P_all + static_cast<size_t>(i) * static_cast<size_t>(num_queries);
                const float inv0 = inv_all[i + 0], inv1 = inv_all[i + 1], inv2 = inv_all[i + 2], inv3 = inv_all[i + 3];
                float* op0 = out + (i + 0) * d_model + h * 32;
                float* op1 = out + (i + 1) * d_model + h * 32;
                float* op2 = out + (i + 2) * d_model + h * 32;
                float* op3 = out + (i + 3) * d_model + h * 32;

                // Half 1 (d = 0..15)
                {
                    float32x4_t o00 = vdupq_n_f32(0.0f), o01 = vdupq_n_f32(0.0f), o02 = vdupq_n_f32(0.0f), o03 = vdupq_n_f32(0.0f);
                    float32x4_t o10 = vdupq_n_f32(0.0f), o11 = vdupq_n_f32(0.0f), o12 = vdupq_n_f32(0.0f), o13 = vdupq_n_f32(0.0f);
                    float32x4_t o20 = vdupq_n_f32(0.0f), o21 = vdupq_n_f32(0.0f), o22 = vdupq_n_f32(0.0f), o23 = vdupq_n_f32(0.0f);
                    float32x4_t o30 = vdupq_n_f32(0.0f), o31 = vdupq_n_f32(0.0f), o32 = vdupq_n_f32(0.0f), o33 = vdupq_n_f32(0.0f);
                    for (int j = 0; j < num_queries; ++j) {
                        float32x4_t p4 = vld1q_f32(sc4 + j * 4);
                        const float* vj = kv + j * 32;
                        float32x4_t v0 = vld1q_f32(vj +  0), v1 = vld1q_f32(vj +  4);
                        float32x4_t v2 = vld1q_f32(vj +  8), v3 = vld1q_f32(vj + 12);
                        o00 = vfmaq_laneq_f32(o00, v0, p4, 0); o01 = vfmaq_laneq_f32(o01, v1, p4, 0); o02 = vfmaq_laneq_f32(o02, v2, p4, 0); o03 = vfmaq_laneq_f32(o03, v3, p4, 0);
                        o10 = vfmaq_laneq_f32(o10, v0, p4, 1); o11 = vfmaq_laneq_f32(o11, v1, p4, 1); o12 = vfmaq_laneq_f32(o12, v2, p4, 1); o13 = vfmaq_laneq_f32(o13, v3, p4, 1);
                        o20 = vfmaq_laneq_f32(o20, v0, p4, 2); o21 = vfmaq_laneq_f32(o21, v1, p4, 2); o22 = vfmaq_laneq_f32(o22, v2, p4, 2); o23 = vfmaq_laneq_f32(o23, v3, p4, 2);
                        o30 = vfmaq_laneq_f32(o30, v0, p4, 3); o31 = vfmaq_laneq_f32(o31, v1, p4, 3); o32 = vfmaq_laneq_f32(o32, v2, p4, 3); o33 = vfmaq_laneq_f32(o33, v3, p4, 3);
                    }
                    vst1q_f32(op0 +  0, vmulq_n_f32(o00, inv0)); vst1q_f32(op0 +  4, vmulq_n_f32(o01, inv0)); vst1q_f32(op0 +  8, vmulq_n_f32(o02, inv0)); vst1q_f32(op0 + 12, vmulq_n_f32(o03, inv0));
                    vst1q_f32(op1 +  0, vmulq_n_f32(o10, inv1)); vst1q_f32(op1 +  4, vmulq_n_f32(o11, inv1)); vst1q_f32(op1 +  8, vmulq_n_f32(o12, inv1)); vst1q_f32(op1 + 12, vmulq_n_f32(o13, inv1));
                    vst1q_f32(op2 +  0, vmulq_n_f32(o20, inv2)); vst1q_f32(op2 +  4, vmulq_n_f32(o21, inv2)); vst1q_f32(op2 +  8, vmulq_n_f32(o22, inv2)); vst1q_f32(op2 + 12, vmulq_n_f32(o23, inv2));
                    vst1q_f32(op3 +  0, vmulq_n_f32(o30, inv3)); vst1q_f32(op3 +  4, vmulq_n_f32(o31, inv3)); vst1q_f32(op3 +  8, vmulq_n_f32(o32, inv3)); vst1q_f32(op3 + 12, vmulq_n_f32(o33, inv3));
                }
                // Half 2 (d = 16..31)
                {
                    float32x4_t o04 = vdupq_n_f32(0.0f), o05 = vdupq_n_f32(0.0f), o06 = vdupq_n_f32(0.0f), o07 = vdupq_n_f32(0.0f);
                    float32x4_t o14 = vdupq_n_f32(0.0f), o15 = vdupq_n_f32(0.0f), o16 = vdupq_n_f32(0.0f), o17 = vdupq_n_f32(0.0f);
                    float32x4_t o24 = vdupq_n_f32(0.0f), o25 = vdupq_n_f32(0.0f), o26 = vdupq_n_f32(0.0f), o27 = vdupq_n_f32(0.0f);
                    float32x4_t o34 = vdupq_n_f32(0.0f), o35 = vdupq_n_f32(0.0f), o36 = vdupq_n_f32(0.0f), o37 = vdupq_n_f32(0.0f);
                    for (int j = 0; j < num_queries; ++j) {
                        float32x4_t p4 = vld1q_f32(sc4 + j * 4);
                        const float* vj = kv + j * 32 + 16;
                        float32x4_t v4 = vld1q_f32(vj +  0), v5 = vld1q_f32(vj +  4);
                        float32x4_t v6 = vld1q_f32(vj +  8), v7 = vld1q_f32(vj + 12);
                        o04 = vfmaq_laneq_f32(o04, v4, p4, 0); o05 = vfmaq_laneq_f32(o05, v5, p4, 0); o06 = vfmaq_laneq_f32(o06, v6, p4, 0); o07 = vfmaq_laneq_f32(o07, v7, p4, 0);
                        o14 = vfmaq_laneq_f32(o14, v4, p4, 1); o15 = vfmaq_laneq_f32(o15, v5, p4, 1); o16 = vfmaq_laneq_f32(o16, v6, p4, 1); o17 = vfmaq_laneq_f32(o17, v7, p4, 1);
                        o24 = vfmaq_laneq_f32(o24, v4, p4, 2); o25 = vfmaq_laneq_f32(o25, v5, p4, 2); o26 = vfmaq_laneq_f32(o26, v6, p4, 2); o27 = vfmaq_laneq_f32(o27, v7, p4, 2);
                        o34 = vfmaq_laneq_f32(o34, v4, p4, 3); o35 = vfmaq_laneq_f32(o35, v5, p4, 3); o36 = vfmaq_laneq_f32(o36, v6, p4, 3); o37 = vfmaq_laneq_f32(o37, v7, p4, 3);
                    }
                    vst1q_f32(op0 + 16, vmulq_n_f32(o04, inv0)); vst1q_f32(op0 + 20, vmulq_n_f32(o05, inv0)); vst1q_f32(op0 + 24, vmulq_n_f32(o06, inv0)); vst1q_f32(op0 + 28, vmulq_n_f32(o07, inv0));
                    vst1q_f32(op1 + 16, vmulq_n_f32(o14, inv1)); vst1q_f32(op1 + 20, vmulq_n_f32(o15, inv1)); vst1q_f32(op1 + 24, vmulq_n_f32(o16, inv1)); vst1q_f32(op1 + 28, vmulq_n_f32(o17, inv1));
                    vst1q_f32(op2 + 16, vmulq_n_f32(o24, inv2)); vst1q_f32(op2 + 20, vmulq_n_f32(o25, inv2)); vst1q_f32(op2 + 24, vmulq_n_f32(o26, inv2)); vst1q_f32(op2 + 28, vmulq_n_f32(o27, inv2));
                    vst1q_f32(op3 + 16, vmulq_n_f32(o34, inv3)); vst1q_f32(op3 + 20, vmulq_n_f32(o35, inv3)); vst1q_f32(op3 + 24, vmulq_n_f32(o36, inv3)); vst1q_f32(op3 + 28, vmulq_n_f32(o37, inv3));
                }
            }
            for (; i < num_queries; ++i) {
                const float* sc = P_all + static_cast<size_t>(i) * static_cast<size_t>(num_queries);
                const float invs = inv_all[i];
                float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f), o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
                float32x4_t o4 = vdupq_n_f32(0.0f), o5 = vdupq_n_f32(0.0f), o6 = vdupq_n_f32(0.0f), o7 = vdupq_n_f32(0.0f);
                for (int j = 0; j < num_queries; ++j) {
                    const float p = sc[j];
                    const float* vj = kv + j * 32;
                    o0 = vfmaq_n_f32(o0, vld1q_f32(vj +  0), p); o1 = vfmaq_n_f32(o1, vld1q_f32(vj +  4), p);
                    o2 = vfmaq_n_f32(o2, vld1q_f32(vj +  8), p); o3 = vfmaq_n_f32(o3, vld1q_f32(vj + 12), p);
                    o4 = vfmaq_n_f32(o4, vld1q_f32(vj + 16), p); o5 = vfmaq_n_f32(o5, vld1q_f32(vj + 20), p);
                    o6 = vfmaq_n_f32(o6, vld1q_f32(vj + 24), p); o7 = vfmaq_n_f32(o7, vld1q_f32(vj + 28), p);
                }
                float* oi = out + i * d_model + h * 32;
                vst1q_f32(oi +  0, vmulq_n_f32(o0, invs)); vst1q_f32(oi +  4, vmulq_n_f32(o1, invs));
                vst1q_f32(oi +  8, vmulq_n_f32(o2, invs)); vst1q_f32(oi + 12, vmulq_n_f32(o3, invs));
                vst1q_f32(oi + 16, vmulq_n_f32(o4, invs)); vst1q_f32(oi + 20, vmulq_n_f32(o5, invs));
                vst1q_f32(oi + 24, vmulq_n_f32(o6, invs)); vst1q_f32(oi + 28, vmulq_n_f32(o7, invs));
            }
            continue;
        }
#endif
        alignas(16) float qh_s[128 * 64], kh_s[128 * 64], vh_s[128 * 64], sc_s[128];
        std::vector<float> qh_v, kh_v, vh_v, sc_v;
        float *qh, *kh, *vh, *sc;
        if (num_queries <= 128 && head_dim <= 64) {
            qh = qh_s; kh = kh_s; vh = vh_s; sc = sc_s;
        } else {
            qh_v.resize(num_queries * head_dim); kh_v.resize(num_queries * head_dim);
            vh_v.resize(num_queries * head_dim); sc_v.resize(num_queries);
            qh = qh_v.data(); kh = kh_v.data(); vh = vh_v.data(); sc = sc_v.data();
        }
        for (int i = 0; i < num_queries; ++i) {
            std::memcpy(&qh[i * head_dim], q + i * d_model + h * head_dim, head_dim * sizeof(float));
            std::memcpy(&kh[i * head_dim], k + i * d_model + h * head_dim, head_dim * sizeof(float));
            std::memcpy(&vh[i * head_dim], v + i * d_model + h * head_dim, head_dim * sizeof(float));
        }
        for (int i = 0; i < num_queries; ++i) {
            const float* qi = &qh[i * head_dim];
            float xmax = -1e30f;
            for (int j = 0; j < num_queries; ++j) {
                const float* kj = &kh[j * head_dim];
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                float s = dot * inv_sqrt_d; sc[j] = s; if (s > xmax) xmax = s;
            }
            float sum = 0.0f;
            for (int j = 0; j < num_queries; ++j) { float ev = fast_base2_exp(sc[j] - xmax); sc[j] = ev; sum += ev; }
            float inv_sum = 1.0f / (sum + 1e-6f);
            float* oi = out + i * d_model + h * head_dim;
            std::memset(oi, 0, head_dim * sizeof(float));
            for (int j = 0; j < num_queries; ++j) {
                float p = sc[j] * inv_sum;
                const float* vj = &vh[j * head_dim];
                for (int d = 0; d < head_dim; ++d) oi[d] += p * vj[d];
            }
        }
    }
}

// =============================================================================
// V3.0 Single-Frame Inference on Isolated Slot (Thread-Safe w/ pl_mutex!)
// =============================================================================
struct FrameProfileV3 {
    double pl_bb = 0, pl_lfm = 0, pl_ccfm = 0, pl_sc = 0, pl_dec = 0, pl_wait = 0;
    double io_rgb = 0, io_ep_inv = 0, io_val_inv = 0, io_dq = 0, io_du = 0;
    double ps_lfm = 0, ps_norm = 0, ps_top = 0, ps_mha = 0, ps_def = 0, ps_ln = 0;
};

static void run_single_frame_v3(
    HwEngineCtx* ctx,
    int slot,
    const int8_t* img_i8_nhwc,
    float* out_logits,
    float* out_boxes,
    HwInferStats& st,
    int omp_t,
    uint64_t frame_seq = 0,
    FrameProfileV3* out_prof = nullptr,
    bool use_slices = false
) {
    (void)omp_t;
    st = HwInferStats{};
    FrameProfileV3 prof{};
    double t_start = now_ms();

    if (!ctx || !ctx->program_loaded || slot < 0 || slot >= ctx->num_slots) {
        st.status = -100;
        st.total_wall_ms = now_ms() - t_start;
        return;
    }

    FrameArenaV3& A = ctx->arenas[slot];
    A.ensure_allocated();
    uint8_t* b1 = ctx->slot_in_virt[slot];
    uint8_t* b3 = ctx->slot_out_virt[slot];
    const bool hw = (ctx->use_sim == 0);

    auto lid = [&](const std::string& name) -> int {
        auto it = ctx->name_to_id.find(name);
        return (it == ctx->name_to_id.end()) ? -1 : it->second;
    };
    auto exec_seg_prof = [&](int seg_id, double& bucket_ms) -> int {
        double before = st.pl_compute_ms;
        int r = ctx->exec_segment(slot, seg_id, st.hw_total_cycles, st.pl_compute_ms, omp_t, frame_seq, &prof.pl_wait, use_slices);
        bucket_ms += (st.pl_compute_ms - before);
        return r;
    };
    auto ln_ps = [&](const float* x, const float* res, const std::string& name, int rows, float* dst) -> int {
        int id = lid(name);
        if (id < 0) return -102;
        const auto& L = ctx->layers[id];
        double ts = now_ms();
        ps_layernorm_f32_impl(x, res, reinterpret_cast<const float*>(ctx->wgt_virt + L.ln_g_off),
                              reinterpret_cast<const float*>(ctx->wgt_virt + L.ln_b_off), dst, rows, L.co, L.ln_eps, omp_t);
        double dt = now_ms() - ts;
        st.ps_ops_ms += dt;
        prof.ps_ln += dt;
        return 0;
    };

    // Helper: run a compiled 100-query Decoder sub-segment on slot (1 or 2 outputs)
    // NOTE: B3 is CPU read-only after init/self-test -> only post-exec dcache_clean_inv_range is needed!
    auto run_dec_seg = [&](int seg_id, const float* x_f32, int id0, int act0, float* dst0,
                           int id1 = -1, int act1 = 0, float* dst1 = nullptr) -> int {
        const auto& L0 = ctx->layers[id0];
        double tp = now_ms();
        int8_t* din_ptr = reinterpret_cast<int8_t*>(b1 + V3Mem::B1_DEC_IN);
        const float inv_in = 1.0f / L0.in_scale;
        if (L0.ci <= 8) {
            std::memset(din_ptr, 0, 112u * 16u);
            for (int q = 0; q < 100; ++q) {
                for (int c = 0; c < L0.ci; ++c) {
                    din_ptr[q * 16 + c] = quant_sym_i8(x_f32[q * L0.ci + c], inv_in);
                }
            }
            if (hw) dcache_clean_range(din_ptr, 112u * 16u);
        } else {
            const size_t n_valid = static_cast<size_t>(100) * L0.ci;
            const size_t n_total = static_cast<size_t>(112) * L0.ci;
            neon_quant_f32_to_i8(x_f32, inv_in, din_ptr, static_cast<int>(n_valid));
            std::memset(din_ptr + n_valid, 0, n_total - n_valid);
            if (hw) dcache_clean_range(din_ptr, n_total);
        }
        double dtp = now_ms() - tp;
        st.im2col_ms += dtp;
        prof.io_dq += dtp;

        auto calc_out_bytes = [&](const HwLayerMetaDesc& L) -> size_t {
            return L.out_i16 ? (static_cast<size_t>(L.tile_count) * 112u * 64u) : (112u * static_cast<size_t>(L.co));
        };

        int rc = exec_seg_prof(seg_id, prof.pl_dec);
        if (rc != 0) return rc;

        double tu = now_ms();
        int ids[2] = {id0, id1};
        int acts[2] = {act0, act1};
        float* dsts[2] = {dst0, dst1};
        uint32_t offs[2] = {V3Mem::B3_DEC_OUT_0, V3Mem::B3_DEC_OUT_1};
        int n_outs = (id1 >= 0) ? 2 : 1;
        for (int oi = 0; oi < n_outs; ++oi) {
            const auto& L = ctx->layers[ids[oi]];
            uint8_t* raw = b3 + offs[oi];
            if (hw) dcache_clean_inv_range(raw, calc_out_bytes(L));
            if (L.out_i16) {
                const int16_t* s16 = reinterpret_cast<const int16_t*>(raw);
                unpack_out_i16_batch(s16, static_cast<int>(L.tile_count), 112, 100, L.co,
                                     L.out_scale, (acts[oi] == 1), dsts[oi]);
            } else {
                const int8_t* s8 = reinterpret_cast<const int8_t*>(raw);
                neon_dequant_i8_to_f32(s8, L.out_scale, dsts[oi], 100 * L.co, (acts[oi] == 1));
            }
        }
        double dtu = now_ms() - tu;
        st.im2col_ms += dtu;
        prof.io_du += dtu;
        return 0;
    };

    int rc = 0;

    // -------------------------------------------------------------------------
    // 1. Copy RGB -> BASE1[slot].rgb_in + Clean & Run SEG_BACKBONE_ENCPROJ
    // -------------------------------------------------------------------------
    {
        double tc = now_ms();
        constexpr size_t rgb_bytes = 640u * 640u * 3u;
        uint8_t* rgb_dst = b1 + V3Mem::B1_RGB_IN;
        std::memcpy(rgb_dst, img_i8_nhwc, rgb_bytes);
        if (hw) dcache_clean_range(rgb_dst, rgb_bytes, 1);
        double dtc = now_ms() - tc;
        st.im2col_ms += dtc;
        prof.io_rgb += dtc;
    }
    if ((rc = exec_seg_prof(SEG_BACKBONE_ENCPROJ, prof.pl_bb)) != 0) goto fail;

    // -------------------------------------------------------------------------
    // 2. Hybrid Encoder 2-Block LFM on S5 (NEON DW7x7/GateMul + PL 1x1/FFN)
    // -------------------------------------------------------------------------
    {
        int id_ep2 = lid("encoder.input_proj.2.conv");
        double ts = now_ms();
        if (hw) dcache_clean_inv_range(b1 + V3Mem::B1_P5_IN, 400u * 256u, 1);
        neon_dequant_i8_to_f32(reinterpret_cast<const int8_t*>(b1 + V3Mem::B1_P5_IN),
                               ctx->layers[id_ep2].out_scale, A.f_lfm_u.data(), 400 * 256);
        { double dt = now_ms() - ts; st.ps_ops_ms += dt; prof.ps_lfm += dt; }

        for (int bi = 0; bi < 2; ++bi) {
            std::string p = "encoder.encoder.0.blocks." + std::to_string(bi);
            int id_inp = lid(p + ".in_proj.0");
            int id_dw  = lid(p + ".dw_conv.0");
            int id_op  = lid(p + ".out_proj.0");
            int id_f0  = lid(p + ".ffn.0");
            int id_f3  = lid(p + ".ffn.3");
            int s_in   = (bi == 0) ? SEG_LFM0_INPROJ  : SEG_LFM1_INPROJ;
            int s_out  = (bi == 0) ? SEG_LFM0_OUTPROJ : SEG_LFM1_OUTPROJ;
            int s_ffn  = (bi == 0) ? SEG_LFM0_FFN     : SEG_LFM1_FFN;

            // 2a. Quantize f_lfm_u -> BASE1.lfm_in & run in_proj (256->768)
            ts = now_ms();
            neon_quant_f32_to_i8(A.f_lfm_u.data(), 1.0f / ctx->layers[id_inp].in_scale,
                                 reinterpret_cast<int8_t*>(b1 + V3Mem::B1_LFM_IN), 400 * 256);
            if (hw) dcache_clean_range(b1 + V3Mem::B1_LFM_IN, 400u * 256u, 1);
            { double dt = now_ms() - ts; st.ps_ops_ms += dt; prof.ps_lfm += dt; }
            if ((rc = exec_seg_prof(s_in, prof.pl_lfm)) != 0) goto fail;

            // 2b. NEON B*x -> DW7x7 -> C*dw -> BASE1.lfm_in (OMP only on heavy DW7x7!)
            ts = now_ms();
            if (hw) dcache_clean_inv_range(b3 + V3Mem::B3_LFM_OUT, 400u * 768u, 1);
            const int8_t* proj_i8 = reinterpret_cast<const int8_t*>(b3 + V3Mem::B3_LFM_OUT);
            const float s_proj = ctx->layers[id_inp].out_scale;
            const float k_bx = (s_proj * s_proj) / ctx->layers[id_dw].in_scale;
            for (int px = 0; px < 400; ++px) {
                const int8_t* pr = proj_i8 + px * 768;
                neon_mul_i8_quant_i8(pr, pr + 512, k_bx, A.a_lfm_bx.data() + px * 256, 256);
            }
            run_dw7x7_i8_neon(ctx, id_dw, A.a_lfm_bx.data(), A.a_lfm_dw.data(), omp_t);
            const float k_cg = (s_proj * ctx->layers[id_dw].out_scale) / ctx->layers[id_op].in_scale;
            int8_t* lfm_g_dst = reinterpret_cast<int8_t*>(b1 + V3Mem::B1_LFM_IN);
            for (int px = 0; px < 400; ++px) {
                neon_mul_i8_quant_i8(proj_i8 + px * 768 + 256, A.a_lfm_dw.data() + px * 256,
                                     k_cg, lfm_g_dst + px * 256, 256);
            }
            if (hw) dcache_clean_range(b1 + V3Mem::B1_LFM_IN, 400u * 256u, 1);
            { double dt = now_ms() - ts; st.ps_ops_ms += dt; prof.ps_lfm += dt; }

            // 2c. Run out_proj (256->256) & NEON ResAdd into f_lfm_u
            if ((rc = exec_seg_prof(s_out, prof.pl_lfm)) != 0) goto fail;
            ts = now_ms();
            if (hw) dcache_clean_inv_range(b3 + V3Mem::B3_LFM_OUT, 400u * 256u, 1);
            neon_resadd_i8_into_f32(reinterpret_cast<const int8_t*>(b3 + V3Mem::B3_LFM_OUT),
                                    ctx->layers[id_op].out_scale, A.f_lfm_u.data(), 400 * 256);
            neon_quant_f32_to_i8(A.f_lfm_u.data(), 1.0f / ctx->layers[id_f0].in_scale,
                                 reinterpret_cast<int8_t*>(b1 + V3Mem::B1_LFM_IN), 400 * 256);
            if (hw) dcache_clean_range(b1 + V3Mem::B1_LFM_IN, 400u * 256u, 1);
            { double dt = now_ms() - ts; st.ps_ops_ms += dt; prof.ps_lfm += dt; }

            // 2d. Run fused on-chip FFN (ffn.0 -> ffn.3) & NEON ResAdd into f_lfm_u
            if ((rc = exec_seg_prof(s_ffn, prof.pl_lfm)) != 0) goto fail;
            ts = now_ms();
            if (hw) dcache_clean_inv_range(b3 + V3Mem::B3_LFM_OUT, 400u * 256u, 1);
            neon_resadd_i8_into_f32(reinterpret_cast<const int8_t*>(b3 + V3Mem::B3_LFM_OUT),
                                    ctx->layers[id_f3].out_scale, A.f_lfm_u.data(), 400 * 256);
            { double dt = now_ms() - ts; st.ps_ops_ms += dt; prof.ps_lfm += dt; }
        }

        // Quantize final f_lfm_u -> BASE1.lfm_in for lateral_convs.0
        ts = now_ms();
        int id_lat0 = lid("encoder.lateral_convs.0.conv");
        neon_quant_f32_to_i8(A.f_lfm_u.data(), 1.0f / ctx->layers[id_lat0].in_scale,
                             reinterpret_cast<int8_t*>(b1 + V3Mem::B1_LFM_IN), 400 * 256);
        if (hw) dcache_clean_range(b1 + V3Mem::B1_LFM_IN, 400u * 256u, 1);
        { double dt = now_ms() - ts; st.ps_ops_ms += dt; prof.ps_lfm += dt; }
    }

    // -------------------------------------------------------------------------
    // 3. Run SEG_CCFM_ENC_VALPROJ (ENTIRE CCFM + dec.input_proj + 3x value_proj + enc_output.proj!)
    // -------------------------------------------------------------------------
    if ((rc = exec_seg_prof(SEG_CCFM_ENC_VALPROJ, prof.pl_ccfm)) != 0) goto fail;

    // -------------------------------------------------------------------------
    // 4. Streaming Zero-f_out_mem FP32 enc_output.norm -> SEG_ENC_SCORE_ARGMAX -> Top-100!
    // -------------------------------------------------------------------------
    {
        const int id_ep = lid("decoder.enc_output.proj");
        const int id_en = lid("decoder.enc_output.norm");
        const int id_es = lid("decoder.enc_score_head");
        const auto& L_ep = ctx->layers[id_ep];
        const auto& L_en = ctx->layers[id_en];
        const auto& L_es = ctx->layers[id_es];
        const float* ln_g = reinterpret_cast<const float*>(ctx->wgt_virt + L_en.ln_g_off);
        const float* ln_b = reinterpret_cast<const float*>(ctx->wgt_virt + L_en.ln_b_off);
        const float inv_es = 1.0f / L_es.in_scale;

        const int16_t* ep_i16 = reinterpret_cast<const int16_t*>(b3 + V3Mem::B3_ENC_PROJ16);
        int8_t* score_in = reinterpret_cast<int8_t*>(b1 + V3Mem::B1_SCORE_I8);

        {
            double tio = now_ms();
            if (hw) dcache_clean_inv_range(b3 + V3Mem::B3_ENC_PROJ16, 8u * 8400u * 64u, 1);
            double dtio = now_ms() - tio;
            st.im2col_ms += dtio;
            prof.io_ep_inv += dtio;

            double tln = now_ms();
#ifdef _OPENMP
            if (omp_t > 1) {
                #pragma omp parallel num_threads(omp_t)
                {
                    const int tid = omp_get_thread_num();
                    const int nt  = omp_get_num_threads();
                    const int t0  = (8400 * tid) / nt;
                    const int t1  = (8400 * (tid + 1)) / nt;
                    for (int t = t0; t < t1; ++t) {
                        if (t + 2 < t1) {
                            for (int ti = 0; ti < 8; ++ti) {
                                __builtin_prefetch(ep_i16 + (static_cast<size_t>(ti) * 8400u + static_cast<size_t>(t + 2)) * 32u, 0, 0);
                            }
                        }
                        fused_enc_norm_token_256(ep_i16, 8400, t, L_ep.out_scale, ln_g, ln_b, L_en.ln_eps,
                                                 score_in + static_cast<size_t>(t) * 256u, inv_es);
                    }
                    if (hw) dcache_clean_range(score_in + static_cast<size_t>(t0) * 256u, static_cast<size_t>(t1 - t0) * 256u, 1);
                }
            } else
#endif
            {
                for (int t = 0; t < 8400; ++t) {
                    if (t + 2 < 8400) {
                        for (int ti = 0; ti < 8; ++ti) {
                            __builtin_prefetch(ep_i16 + (static_cast<size_t>(ti) * 8400u + static_cast<size_t>(t + 2)) * 32u, 0, 0);
                        }
                    }
                    fused_enc_norm_token_256(ep_i16, 8400, t, L_ep.out_scale, ln_g, ln_b, L_en.ln_eps,
                                             score_in + static_cast<size_t>(t) * 256u, inv_es);
                }
                if (hw) dcache_clean_range(score_in, 8400u * 256u, 1);
            }
            double dtln = now_ms() - tln;
            st.ps_ops_ms += dtln;
            prof.ps_norm += dtln;
        }

        // Run SEG_ENC_SCORE_ARGMAX (PL enc_score_head + 120-LUT ArgMax20 -> 33.6 KB!)
        if ((rc = exec_seg_prof(SEG_ENC_SCORE_ARGMAX, prof.pl_sc)) != 0) goto fail;

        // Top-100 select from 33.6 KB ArgMax20 + exact FP32 LN recompute ONLY on Top-100 tokens!
        double ttop = now_ms();
        if (hw) dcache_clean_inv_range(b3 + V3Mem::B3_ARGMAX20, 33664u, 1);
        const uint32_t* am_u32 = reinterpret_cast<const uint32_t*>(b3 + V3Mem::B3_ARGMAX20);
        struct AmEntry { int16_t sc; int32_t idx; };
        std::vector<AmEntry> items(8400u);
        for (int t = 0; t < 8400; ++t) {
            int16_t sc = (t < static_cast<int>(ctx->valid_mask.size()) && ctx->valid_mask[t] == 0u)
                       ? static_cast<int16_t>(-32768)
                       : static_cast<int16_t>(am_u32[t] & 0xFFFFu);
            items[t] = {sc, t};
        }
        std::partial_sort(items.begin(), items.begin() + 100, items.end(),
                          [](const AmEntry& a, const AmEntry& b) { return (a.sc != b.sc) ? (a.sc > b.sc) : (a.idx < b.idx); });
        for (int q = 0; q < 100; ++q) {
            int ti = items[q].idx;
            alignas(16) float x_tok[256];
            unpack_out_i16_token(ep_i16, 8, 8400, ti, 256, L_ep.out_scale, false, x_tok);
            layernorm_row_f32(x_tok, nullptr, ln_g, ln_b, &A.f_tgt[q * 256], 256, L_en.ln_eps);
            std::memcpy(&A.f_top_anc[q * 4], &ctx->anchors[ti * 4], 4 * sizeof(float));
        }
        double dttop = now_ms() - ttop;
        st.ps_ops_ms += dttop;
        prof.ps_top += dttop;
    }

    // -------------------------------------------------------------------------
    // 5. enc_bbox_head + 3-Layer RT-DETRv2 Discrete Sampling Decoder
    // -------------------------------------------------------------------------
    if ((rc = run_dec_seg(SEG_DEC_ENC_BBOX0, A.f_tgt.data(), lid("decoder.enc_bbox_head.layers.0"), 1, A.f_eb0.data())) != 0) goto fail;
    if ((rc = run_dec_seg(SEG_DEC_ENC_BBOX1, A.f_eb0.data(), lid("decoder.enc_bbox_head.layers.1"), 1, A.f_eb1.data())) != 0) goto fail;
    if ((rc = run_dec_seg(SEG_DEC_ENC_BBOX2, A.f_eb1.data(), lid("decoder.enc_bbox_head.layers.2"), 0, A.f_eb2.data())) != 0) goto fail;
    {
        double ts = now_ms();
        for (int i = 0; i < 400; ++i) A.f_ref[i] = sigmoid_f(A.f_eb2[i] + A.f_top_anc[i]);
        double dt = now_ms() - ts;
        st.ps_ops_ms += dt;
        prof.ps_ln += dt;
    }

    {
        const int dec_base_seg[3] = {SEG_DEC_L0_QK, SEG_DEC_L1_QK, SEG_DEC_L2_QK};
        const uint32_t val_offs[3] = {V3Mem::B3_VAL_I8_0, V3Mem::B3_VAL_I8_1, V3Mem::B3_VAL_I8_2};
        const int vp_ids[3] = {
            lid("decoder.decoder.layers.0.cross_attn.value_proj"),
            lid("decoder.decoder.layers.1.cross_attn.value_proj"),
            lid("decoder.decoder.layers.2.cross_attn.value_proj")
        };
        const int id_qp0 = lid("decoder.query_pos_head.layers.0");
        const int id_qp1 = lid("decoder.query_pos_head.layers.1");

        for (int li = 0; li < 3; ++li) {
            std::string p  = "decoder.decoder.layers." + std::to_string(li);
            std::string bp = "decoder.dec_bbox_head."  + std::to_string(li);
            int sb = dec_base_seg[li];

            if ((rc = run_dec_seg(SEG_DEC_QP0, A.f_ref.data(), id_qp0, 1, A.f_qp0.data())) != 0) goto fail;
            if ((rc = run_dec_seg(SEG_DEC_QP1, A.f_qp0.data(), id_qp1, 0, A.f_qp.data()))  != 0) goto fail;

            {
                double ts = now_ms();
                for (int i = 0; i < 25600; ++i) A.f_qin[i] = A.f_tgt[i] + A.f_qp[i];
                double dt = now_ms() - ts;
                st.ps_ops_ms += dt;
                prof.ps_ln += dt;
            }
            if ((rc = run_dec_seg(sb + 0, A.f_qin.data(), lid(p + ".self_attn.q_proj"), 0, A.f_Q.data(),
                                  lid(p + ".self_attn.k_proj"), 0, A.f_K.data())) != 0) goto fail;
            if ((rc = run_dec_seg(sb + 1, A.f_tgt.data(), lid(p + ".self_attn.v_proj"), 0, A.f_V.data())) != 0) goto fail;
            {
                double ts = now_ms();
                ps_mha_qk_pv_f32_impl(A.f_Q.data(), A.f_K.data(), A.f_V.data(), A.f_sa.data(), 100, 8, 32, omp_t);
                double dt = now_ms() - ts;
                st.ps_ops_ms += dt;
                prof.ps_mha += dt;
            }
            if ((rc = run_dec_seg(sb + 2, A.f_sa.data(), lid(p + ".self_attn.out_proj"), 0, A.f_sa_out.data())) != 0) goto fail;
            if ((rc = ln_ps(A.f_tgt.data(), A.f_sa_out.data(), p + ".norm1", 100, A.f_tgt_next.data())) != 0) goto fail;
            A.f_tgt.swap(A.f_tgt_next);

            {
                double ts = now_ms();
                for (int i = 0; i < 25600; ++i) A.f_qin[i] = A.f_tgt[i] + A.f_qp[i];
                double dt = now_ms() - ts;
                st.ps_ops_ms += dt;
                prof.ps_ln += dt;
            }
            if ((rc = run_dec_seg(sb + 3, A.f_qin.data(), lid(p + ".cross_attn.sampling_offsets"), 0, A.f_offs.data(),
                                  lid(p + ".cross_attn.attention_weights"), 0, A.f_aw_raw.data())) != 0) goto fail;
            {
                if (hw) {
                    double tio = now_ms();
                    dcache_clean_inv_range(b3 + val_offs[li], 8400u * 256u, 1);
                    double dtio = now_ms() - tio;
                    st.im2col_ms += dtio;
                    prof.io_val_inv += dtio;
                }
                double ts = now_ms();
                ps_base2_softmax_f32_impl(A.f_aw_raw.data(), A.f_aw.data(), 800, 12, 1);
                for (int q = 0; q < 100; ++q) {
                    float rx = A.f_ref[q * 4 + 0], ry = A.f_ref[q * 4 + 1];
                    float rw = A.f_ref[q * 4 + 2] * 0.125f, rh = A.f_ref[q * 4 + 3] * 0.125f;
                    for (int h = 0; h < 8; ++h) {
                        for (int k = 0; k < 12; ++k) {
                            int idx = (q * 8 + h) * 12 + k;
                            A.f_locs[idx * 2 + 0] = rx + A.f_offs[idx * 2 + 0] * rw;
                            A.f_locs[idx * 2 + 1] = ry + A.f_offs[idx * 2 + 1] * rh;
                        }
                    }
                }
                const int8_t* val_ptr = reinterpret_cast<const int8_t*>(b3 + val_offs[li]);
                ps_discrete_ms_deform_attn_i8_impl(val_ptr, ctx->layers[vp_ids[li]].out_scale,
                                                   A.f_locs.data(), A.f_aw.data(), A.f_ca.data(), 100, 8, 32, omp_t);
                double dt = now_ms() - ts;
                st.ps_ops_ms += dt;
                prof.ps_def += dt;
            }
            if ((rc = run_dec_seg(sb + 4, A.f_ca.data(), lid(p + ".cross_attn.output_proj"), 0, A.f_ca_out.data())) != 0) goto fail;
            if ((rc = ln_ps(A.f_tgt.data(), A.f_ca_out.data(), p + ".norm2", 100, A.f_tgt_next.data())) != 0) goto fail;
            A.f_tgt.swap(A.f_tgt_next);

            // Fused on-chip linear1 -> linear2 (output is linear2's out_scale)
            {
                int id_l1 = lid(p + ".linear1"), id_l2 = lid(p + ".linear2");
                const auto& L1 = ctx->layers[id_l1];
                const auto& L2 = ctx->layers[id_l2];
                double tp = now_ms();
                int8_t* din_ptr = reinterpret_cast<int8_t*>(b1 + V3Mem::B1_DEC_IN);
                neon_quant_f32_to_i8(A.f_tgt.data(), 1.0f / L1.in_scale, din_ptr, 100 * 256);
                std::memset(din_ptr + 100 * 256, 0, 12u * 256u);
                if (hw) dcache_clean_range(din_ptr, 112u * 256u, 1);
                { double dt = now_ms() - tp; st.im2col_ms += dt; prof.io_dq += dt; }
                if ((rc = exec_seg_prof(sb + 5, prof.pl_dec)) != 0) goto fail;
                double tu = now_ms();
                if (hw) dcache_clean_inv_range(b3 + V3Mem::B3_DEC_OUT_0, 112u * 256u, 1);
                neon_dequant_i8_to_f32(reinterpret_cast<const int8_t*>(b3 + V3Mem::B3_DEC_OUT_0),
                                       L2.out_scale, A.f_ff1.data(), 100 * 256);
                { double dt = now_ms() - tu; st.im2col_ms += dt; prof.io_du += dt; }
            }
            if ((rc = ln_ps(A.f_tgt.data(), A.f_ff1.data(), p + ".norm3", 100, A.f_tgt_next.data())) != 0) goto fail;
            A.f_tgt.swap(A.f_tgt_next);

            if ((rc = run_dec_seg(sb + 6, A.f_tgt.data(), lid(bp + ".layers.0"), 1, A.f_db0.data()))   != 0) goto fail;
            if ((rc = run_dec_seg(sb + 7, A.f_db0.data(), lid(bp + ".layers.1"), 1, A.f_db1.data()))   != 0) goto fail;
            if ((rc = run_dec_seg(sb + 8, A.f_db1.data(), lid(bp + ".layers.2"), 0, A.f_delta.data())) != 0) goto fail;
            {
                double ts = now_ms();
                for (int i = 0; i < 400; ++i) A.f_ref[i] = sigmoid_f(A.f_delta[i] + inv_sigmoid_f(A.f_ref[i]));
                double dt = now_ms() - ts;
                st.ps_ops_ms += dt;
                prof.ps_ln += dt;
            }
            if (li == 2) {
                if ((rc = run_dec_seg(SEG_DEC_SCORE2, A.f_tgt.data(), lid("decoder.dec_score_head.2"), 0, A.f_logits.data())) != 0) goto fail;
                std::memcpy(out_logits, A.f_logits.data(), 100u * 20u * sizeof(float));
                std::memcpy(out_boxes,  A.f_ref.data(),    100u * 4u  * sizeof(float));
            }
        }
    }

    st.total_wall_ms = now_ms() - t_start;
    st.status = 0;
    if (out_prof) *out_prof = prof;
    return;

fail:
    st.total_wall_ms = now_ms() - t_start;
    st.status = rc;
}

// =============================================================================
// Gate 4 Real-Weight Golden Vector Exporter (hw/rtl/sim_v3/ -> xsim Part B!)
// Matches run_v3_xsim_gates.py & tb_v3_cmd_chain.sv schema 100% bit-for-bit!
// =============================================================================
struct Gate4SlicePacker {
    const HwEngineCtx* ctx;
    std::vector<uint8_t> r0;
    std::vector<uint8_t> r1;
    std::vector<V3Cmd256> cmds;

    explicit Gate4SlicePacker(const HwEngineCtx* c) : ctx(c) {}

    uint32_t append_r0(const void* data, uint32_t nbytes) {
        uint32_t off = static_cast<uint32_t>(r0.size());
        uint32_t al  = (nbytes + 15u) & ~15u;
        r0.resize(off + al, 0);
        std::memcpy(r0.data() + off, data, nbytes);
        return off >> 4;
    }

    uint32_t append_lut8(int act_kind, float s_src, float s_dst) {
        int8_t lut[256];
        const float inv = 1.0f / s_dst;
        for (int q = -128; q <= 127; ++q) {
            float v = static_cast<float>(q) * s_src;
            if (act_kind == 1 && v < 0.0f) v = 0.0f;
            else if (act_kind == 2) v = silu_f(v);
            lut[q + 128] = quant_sym_i8(v, inv);
        }
        return append_r0(lut, 256u);
    }

    uint32_t append_lut16(int act_kind, float s_src, float s_dst) {
        int16_t lut[256];
        const double inv = 1.0 / static_cast<double>(s_dst);
        for (int q = -128; q <= 127; ++q) {
            double v = static_cast<double>(q) * static_cast<double>(s_src);
            if (act_kind == 2) v = v / (1.0 + std::exp(-v));
            int64_t q16 = static_cast<int64_t>(std::llround(v * inv * 128.0));
            if (q16 > 32767) q16 = 32767; else if (q16 < -32767) q16 = -32767;
            lut[q + 128] = static_cast<int16_t>(q16);
        }
        return append_r0(lut, 512u);
    }

    // Emit a layer's tiles packing real weights directly into compact r0 starting from beat 0!
    void emit_layer_packed(
        int lid, uint32_t first_wm,
        uint32_t sp, uint32_t sb, uint32_t srs,
        uint32_t dp, uint32_t db, uint32_t drs, uint32_t dch,
        uint32_t oh, uint32_t ow, uint32_t ih, uint32_t iw,
        uint32_t act_mode, uint32_t silu_beat, bool dense_packed = true
    ) {
        const auto& L = ctx->layers[lid];
        const HwBenchTileDesc* ts = ctx->layer_tiles.data() + L.tile_start;
        const bool is_sp = (L.is_sparse != 0);
        const uint32_t kh_m = (L.kh == 1) ? 0u : ((L.kh == 3) ? 1u : 2u);
        const uint32_t ic_b = is_sp ? (L.ci / 16u) : ((L.ci <= 8u) ? 1u : (L.ci / 8u));
        const bool eff_dp = (!is_sp && L.ci > 8u && dense_packed);
        uint32_t wm0 = first_wm;
        if (act_mode == 2u) {
            cmds.push_back(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 1u, WTGT_SILU_LUT, silu_beat, 16u, 0u));
            wm0 |= WAIT_W;
        }
        for (uint32_t ti = 0u; ti < L.tile_count; ++ti) {
            const auto& T = ts[ti];
            uint32_t w0_b = append_r0(ctx->wgt_virt + T.w0_off, T.w0_bytes);
            uint32_t w1_b = append_r0(ctx->wgt_virt + T.w1_off, T.w1_bytes);
            uint32_t pm_b = append_r0(ctx->wgt_virt + T.param_off, T.param_bytes);
            if (is_sp) {
                uint32_t wb = ti & 1u;
                cmds.push_back(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 3u,
                    wb ? WTGT_WBUF1 : WTGT_WBUF0, w0_b, T.w0_bytes >> 4, 0u,
                    wb ? WTGT_IBUF1 : WTGT_IBUF0, w1_b, T.w1_bytes >> 4, 0u,
                    WTGT_PARAM, pm_b, T.param_bytes >> 4, 0u));
                cmds.push_back(make_cmd_compute(
                    (ti == 0u ? (wm0 | WAIT_W) : WAIT_W), COP_PE_SP24, act_mode, false, sp, dp, wb,
                    false, (L.stride == 2), (L.pad > 0), kh_m, false, false, false, 0u, false, false,
                    oh, ow, ih, iw, ic_b, sb, db, 0u, 0u, 0u, 0u, srs, drs, dch, ti * 2u
                ));
            } else {
                cmds.push_back(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 3u,
                    WTGT_WBUF0, w0_b, T.w0_bytes >> 4, 0u,
                    WTGT_WBUF1, w1_b, T.w1_bytes >> 4, 0u,
                    WTGT_PARAM, pm_b, T.param_bytes >> 4, 0u));
                cmds.push_back(make_cmd_compute(
                    (ti == 0u ? (wm0 | WAIT_W) : WAIT_W), COP_PE_DENSE, act_mode, (L.out_i16 != 0), sp, dp, 0u,
                    false, (L.stride == 2), (L.pad > 0), kh_m, false, eff_dp, false, 0u, false, false,
                    oh, ow, ih, iw, ic_b, sb, db, 0u, 0u, 0u, 0u, srs, drs, dch, ti * 2u
                ));
            }
        }
    }
};

static bool write_bin_file(const std::string& path, const void* data, size_t nbytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
    return f.good();
}

static int export_gate4_vectors_impl(HwEngineCtx* ctx, const int8_t* frame0_rgb, const char* out_dir_c) {
    if (!ctx || !ctx->program_loaded || !frame0_rgb || !out_dir_c) return -400;
    std::string out_dir(out_dir_c);
    make_dir_if_needed(out_dir);

    auto lid = [&](const std::string& name) -> int {
        auto it = ctx->name_to_id.find(name);
        return (it == ctx->name_to_id.end()) ? -1 : it->second;
    };

    // First run frame0 in SimStateV3 so slot 0 BASE1/BASE2/BASE3 hold REAL intermediate activations!
    std::vector<float> tmp_logits(100u * 20u), tmp_boxes(100u * 4u);
    HwInferStats tmp_st{};
    run_single_frame_v3(ctx, 0, frame0_rgb, tmp_logits.data(), tmp_boxes.data(), tmp_st, default_omp_threads());
    if (tmp_st.status != 0) return tmp_st.status;

    // Export full compiled 126-layer V3.0 command stream for audit
    write_bin_file(out_dir + "/full_model_cmds.bin",
                   ctx->prog_cmds.data(), ctx->prog_cmds.size() * sizeof(V3Cmd256));

    struct SliceMeta {
        std::string name;
        uint32_t cmd_count, pc_start, pc_end, out_base_sel, out_beat_off, exp_beats;
    };
    std::vector<SliceMeta> manifest_slices;

    auto finalize_slice = [&](const std::string& name, Gate4SlicePacker& P, uint32_t exp_beats) -> int {
        P.cmds.push_back(make_cmd_barrier(WAIT_ALL, true));
        uint32_t pc_end = static_cast<uint32_t>(P.cmds.size() - 1u);
        std::vector<V3SegRange> one_seg(1);
        one_seg[0] = {0u, pc_end, true};
        std::vector<uint8_t> r2(2u * 1024u * 1024u, 0);
        std::vector<uint8_t> r3(2u * 1024u * 1024u, 0);
        uint32_t lims[4] = {
            static_cast<uint32_t>(P.r0.size()),
            static_cast<uint32_t>(P.r1.size()),
            static_cast<uint32_t>(r2.size()),
            static_cast<uint32_t>(r3.size())
        };
        V3AuditResult aud = audit_v3_program(P.cmds, one_seg, lims);
        if (aud.hazards != 0) {
            std::fprintf(stderr, "[Gate4 Export] Slice %s failed Gate 1 audit (%d hazards): %s\n",
                         name.c_str(), aud.hazards, aud.messages.empty() ? "" : aud.messages[0].c_str());
            return -401;
        }
        SimStateV3 s;
        std::memcpy(s.cmd_bram.data(), P.cmds.data(), P.cmds.size() * sizeof(V3Cmd256));
        s.base_ptr[0] = P.r0.data(); s.base_len[0] = lims[0];
        s.base_ptr[1] = P.r1.data(); s.base_len[1] = lims[1];
        s.base_ptr[2] = r2.data();   s.base_len[2] = lims[2];
        s.base_ptr[3] = r3.data();   s.base_len[3] = lims[3];
        int rc = s.run_segment(0u, pc_end, 1);
        if (rc != 0) return rc;

        std::string sdir = out_dir + "/" + name;
        make_dir_if_needed(sdir);
        if (!write_bin_file(sdir + "/cmds.bin",       P.cmds.data(), P.cmds.size() * sizeof(V3Cmd256))) return -402;
        if (!write_bin_file(sdir + "/r0_wgt_lut.bin", P.r0.data(),   P.r0.size())) return -402;
        if (!write_bin_file(sdir + "/r1_in.bin",      P.r1.data(),   P.r1.size())) return -402;
        if (!write_bin_file(sdir + "/exp_out.bin",    r3.data(),     static_cast<size_t>(exp_beats) * 16u)) return -402;
        manifest_slices.push_back({name, static_cast<uint32_t>(P.cmds.size()), 0u, pc_end, 3u, 0u, exp_beats});
        return 0;
    };

    // --- Slice 0: Real Stem (PACK_RGB3 + conv1_1 -> conv1_2(dense_packed, SILU_LUT) -> conv1_3 -> 8-px MaxPool3x3_s2!) ---
    {
        Gate4SlicePacker P(ctx);
        // Crop top-left 16x64x3 real RGB from frame_0 (64*3 = 192 B = 12 beats/row, exact 16B aligned!)
        P.r1.resize(16u * 192u, 0);
        for (uint32_t y = 0; y < 16u; ++y) {
            std::memcpy(P.r1.data() + y * 192u, frame0_rgb + y * 640u * 3u, 192u);
        }
        int id_c1 = lid("backbone.conv1.conv1_1.conv");
        int id_c2 = lid("backbone.conv1.conv1_2.conv");
        int id_c3 = lid("backbone.conv1.conv1_3.conv");
        float s0_in = ctx->layers[lid("backbone.res_layers.0.blocks.0.branch2a.conv")].in_scale;
        uint32_t lut_c2 = P.append_lut8(1, ctx->layers[id_c2].out_scale, ctx->layers[id_c3].in_scale);
        uint32_t lut_c3 = P.append_lut8(1, ctx->layers[id_c3].out_scale, s0_in);
        uint32_t rs64_1  = uram_row_stride(64u, 1u); // 8
        uint32_t rs32_2  = uram_row_stride(32u, 2u); // 4
        uint32_t rs32_4  = uram_row_stride(32u, 4u); // 8
        uint32_t rs16_4  = uram_row_stride(16u, 4u); // 4
        P.cmds.push_back(make_cmd_din(WAIT_ALL, 1u, 0u, 0u, PACK_RGB3, false, false, false,
                                      12u, 12u, 0u, 64u, 1u, rs64_1, 1u, 0u, 16u));
        P.emit_layer_packed(id_c1, WAIT_DIN, 0u, 0u, rs64_1, 1u, 0u, rs32_2, 2u, 8u, 32u, 16u, 64u, 1u, 0u, false);
        P.emit_layer_packed(id_c2, WAIT_C,   1u, 0u, rs32_2, 0u, 0u, rs32_2, 2u, 8u, 32u, 8u,  32u, 2u, lut_c2, true);
        P.emit_layer_packed(id_c3, WAIT_C,   0u, 0u, rs32_2, 1u, 0u, rs32_4, 4u, 8u, 32u, 8u,  32u, 2u, lut_c3, true);
        P.cmds.push_back(make_cmd_compute(
            WAIT_C, COP_VEC_MAXPOOL, 0u, false, 1u, 0u, 0u,
            false, true, true, 1u, false, false, false, 0u, false, false,
            4u, 16u, 8u, 32u, 4u, 0u, 2048u, 0u, 0u, 0u, 0u, rs32_4, rs16_4, 4u, 0u
        ));
        P.cmds.push_back(make_cmd_dout(WAIT_C, 3u, 0u, 0u, false, 64u, 64u, 2048u, 16u, 4u, rs16_4, 4u, 256u));
        int rc = finalize_slice("s0_stem_rgb3_maxpool", P, 256u);
        if (rc != 0) return rc;
    }

    // --- Slice 1: Real Backbone S1 (SP24 + Q8.7 Dual-Tap RES_DUAL blk0 & blk1 + 4-px AvgPool2x2_i16!) ---
    {
        Gate4SlicePacker P(ctx);
        // Synthetic deterministic real-scale input activations (32x8x64 and 16x4x64)
        const uint32_t in0a_bytes = 8u * 32u * 64u;   // 16384 B (1024 beats)
        const uint32_t insh_bytes = 4u * 16u * 64u;   // 4096 B  (256 beats)
        P.r1.resize(in0a_bytes + insh_bytes, 0);
        for (uint32_t i = 0; i < in0a_bytes; ++i) P.r1[i] = static_cast<uint8_t>((i * 19 + 7) & 0x7F);
        for (uint32_t i = 0; i < insh_bytes; ++i) P.r1[in0a_bytes + i] = static_cast<uint8_t>((i * 23 + 3) & 0x7F);

        int id_sh = lid("backbone.res_layers.1.blocks.0.short.conv.conv");
        int id_0a = lid("backbone.res_layers.1.blocks.0.branch2a.conv");
        int id_0b = lid("backbone.res_layers.1.blocks.0.branch2b.conv");
        int id_1a = lid("backbone.res_layers.1.blocks.1.branch2a.conv");
        int id_1b = lid("backbone.res_layers.1.blocks.1.branch2b.conv");
        int id_nx = lid("backbone.res_layers.2.blocks.0.branch2a.conv");
        int id_av = lid("backbone.res_layers.2.blocks.0.short.conv.conv");

        uint32_t lut_0a = P.append_lut8(1, ctx->layers[id_0a].out_scale, ctx->layers[id_0b].in_scale);
        uint32_t lut_1a = P.append_lut8(1, ctx->layers[id_1a].out_scale, ctx->layers[id_1b].in_scale);
        uint32_t m0a = 0, m0b = 0, sh0 = 0, m1a = 0, m1b = 0, sh1 = 0, mav = 0, shav = 0;
        calc_dual_m_sh(static_cast<double>(ctx->layers[id_0b].out_scale) / ctx->layers[id_1a].in_scale,
                       static_cast<double>(ctx->layers[id_sh].out_scale) / ctx->layers[id_1a].in_scale, m0a, m0b, sh0);
        calc_dual_m_sh(static_cast<double>(ctx->layers[id_1b].out_scale) / ctx->layers[id_nx].in_scale,
                       static_cast<double>(ctx->layers[id_1a].in_scale)  / ctx->layers[id_nx].in_scale, m1a, m1b, sh1);
        calc_avg_i16_m_sh(ctx->layers[id_nx].in_scale, ctx->layers[id_av].in_scale, mav, shav);

        uint32_t rs32_4  = uram_row_stride(32u, 4u);  // 8
        uint32_t rs16_4  = uram_row_stride(16u, 4u);  // 4
        uint32_t rs16_8  = uram_row_stride(16u, 8u);  // 8
        uint32_t rs16_16 = uram_row_stride(16u, 16u); // 16
        uint32_t rs8_8   = uram_row_stride(8u, 8u);   // 8

        P.cmds.push_back(make_cmd_din(WAIT_ALL, 1u, 0u, 0u, PACK_RAW, false, false, false,
                                      128u, 128u, 0u, 32u, 4u, rs32_4, 4u, 0u, 8u));
        P.cmds.push_back(make_cmd_din(WAIT_DIN, 1u, in0a_bytes >> 4, 0u, PACK_RAW, false, false, false,
                                      64u, 64u, 2048u, 16u, 4u, rs16_4, 4u, 0u, 4u));
        P.emit_layer_packed(id_sh, WAIT_DIN, 0u, 2048u, rs16_4, 1u, 2048u, rs16_8, 8u, 4u, 16u, 4u, 16u, 0u, 0u);
        P.emit_layer_packed(id_0a, WAIT_C,   0u, 0u,    rs32_4, 1u, 0u,    rs16_8, 8u, 4u, 16u, 8u, 32u, 2u, lut_0a);
        P.emit_layer_packed(id_0b, WAIT_C,   1u, 0u,    rs16_8, 0u, 0u,    rs16_8, 8u, 4u, 16u, 4u, 16u, 0u, 0u);
        // blk0 RES_DUAL (sub_op=0): Pool0[0] + Pool1[2048] -> res0_i16=Pool0[2048], blk0_q=Pool1[0]
        P.cmds.push_back(make_cmd_compute(
            WAIT_ALL, COP_VEC_RES_DUAL, 0u, false, 0u, 0u, 0u,
            false, false, false, 0u, false, false, true, 2048u, true, true,
            4u, 16u, 4u, 16u, 8u, 0u, 2048u, 0u, m0a, m0b, sh0, rs16_8, rs16_16, 0u, 0u, 0u
        ));
        // Dump res0_i16 -> BASE2[0], blk0_q -> BASE2[1024]
        P.cmds.push_back(make_cmd_dout(WAIT_C,    2u, 0u,    0u, false, 256u, 256u, 2048u, 16u, 16u, rs16_16, 4u, 1024u));
        P.cmds.push_back(make_cmd_dout(WAIT_DOUT, 2u, 1024u, 1u, false, 128u, 128u, 0u,    16u, 8u,  rs16_8,  4u, 512u));
        // blk1: load blk0_q -> Pool0[0], run 1a -> 1b, load res0_i16 -> Pool1[2048]
        P.cmds.push_back(make_cmd_din(WAIT_DOUT, 2u, 1024u, 0u, PACK_RAW, false, false, false,
                                      128u, 128u, 0u, 16u, 8u, rs16_8, 8u, 0u, 4u));
        P.emit_layer_packed(id_1a, WAIT_DIN, 0u, 0u, rs16_8, 1u, 0u, rs16_8, 8u, 4u, 16u, 4u, 16u, 2u, lut_1a);
        P.emit_layer_packed(id_1b, WAIT_C,   1u, 0u, rs16_8, 0u, 0u, rs16_8, 8u, 4u, 16u, 4u, 16u, 0u, 0u);
        P.cmds.push_back(make_cmd_din(WAIT_C, 2u, 0u, 1u, PACK_RAW, false, false, false,
                                      256u, 256u, 2048u, 16u, 16u, rs16_16, 16u, 0u, 4u));
        // blk1 RES_DUAL (sub_op=1): Pool0[0] + Pool1[2048] -> res1_i16=Pool0[2048], stage_next=Pool1[0]
        P.cmds.push_back(make_cmd_compute(
            WAIT_ALL, COP_VEC_RES_DUAL, 0u, false, 0u, 0u, 0u,
            true, false, false, 0u, false, false, true, 2048u, true, true,
            4u, 16u, 4u, 16u, 8u, 0u, 2048u, 0u, m1a, m1b, sh1, rs16_8, rs16_16, 0u, 0u, 0u
        ));
        // Dump stage_next (512 beats) to BASE3[0..511]
        P.cmds.push_back(make_cmd_dout(WAIT_C, 3u, 0u, 1u, false, 128u, 128u, 0u, 16u, 8u, rs16_8, 4u, 512u));
        // Chain 4-px AvgPool2x2_i16 -> Pool1[0] -> dump (128 beats) to BASE3[512..639]!
        P.cmds.push_back(make_cmd_compute(
            WAIT_DOUT, COP_VEC_AVG_I16, 0u, false, 0u, 1u, 0u,
            false, true, false, 0u, false, false, true, 0u, false, false,
            2u, 8u, 4u, 16u, 8u, 2048u, 0u, 0u, mav, 0u, shav, rs16_16, rs8_8, 8u, 0u
        ));
        P.cmds.push_back(make_cmd_dout(WAIT_C, 3u, 512u, 1u, false, 64u, 64u, 0u, 8u, 8u, rs8_8, 2u, 128u));
        int rc = finalize_slice("s1_backbone_res_dual_avg", P, 640u);
        if (rc != 0) return rc;
    }

    // --- Slice 2: Real CCFM fpn_blocks.0 (din_up2x + DIN_LUT + dst_cb_off concat + 6 convs + COP_VEC_LUT16 relu=0!) ---
    {
        Gate4SlicePacker P(ctx);
        // Real p4_in crop (8x16x256 = 32768 B) + lat0 crop (4x8x256 = 8192 B)
        const uint32_t lat0_bytes = 4u * 8u * 256u;
        const uint32_t p4_bytes   = 8u * 16u * 256u;
        P.r1.resize(lat0_bytes + p4_bytes, 0);
        for (uint32_t y = 0; y < 4u; ++y) {
            std::memcpy(P.r1.data() + y * 8u * 256u, ctx->trans_virt + V3Mem::B2_LAT0 + y * 20u * 256u, 8u * 256u);
        }
        for (uint32_t y = 0; y < 8u; ++y) {
            std::memcpy(P.r1.data() + lat0_bytes + y * 16u * 256u, ctx->slot_in_virt[0] + V3Mem::B1_P4_IN + y * 40u * 256u, 16u * 256u);
        }
        const std::string pf = "encoder.fpn_blocks.0";
        int id_lat0 = lid("encoder.lateral_convs.0.conv");
        int id_lat1 = lid("encoder.lateral_convs.1.conv");
        int ic1 = lid(pf + ".conv1.conv"), ic2 = lid(pf + ".conv2.conv");
        int ib0 = lid(pf + ".bottlenecks.0.conv"), ib1 = lid(pf + ".bottlenecks.1.conv"), ib2 = lid(pf + ".bottlenecks.2.conv");
        int ic3 = lid(pf + ".conv3.conv");

        uint32_t din_lut = P.append_lut8(2, ctx->layers[id_lat0].out_scale, ctx->layers[ic1].in_scale);
        uint32_t lut_c1  = P.append_lut8(2, ctx->layers[ic1].out_scale, ctx->layers[ib0].in_scale);
        uint32_t lut_b0  = P.append_lut8(2, ctx->layers[ib0].out_scale, ctx->layers[ib1].in_scale);
        uint32_t lut_b1  = P.append_lut8(2, ctx->layers[ib1].out_scale, ctx->layers[ib2].in_scale);
        uint32_t l16a    = P.append_lut16(2, ctx->layers[ib2].out_scale, ctx->layers[ic3].in_scale);
        uint32_t l16b    = P.append_lut16(2, ctx->layers[ic2].out_scale, ctx->layers[ic3].in_scale);
        uint32_t lut_c3  = P.append_lut8(2, ctx->layers[ic3].out_scale, ctx->layers[id_lat1].in_scale);

        P.cmds.push_back(make_cmd_load_w(WAIT_ALL, 0u, 1u, WTGT_DIN_LUT, din_lut, 16u, 0u));
        P.cmds.push_back(make_cmd_din(WAIT_W, 1u, 0u, 0u, PACK_RAW, true, true, false,
                                      128u, 128u, 0u, 8u, 16u, 32u, 32u, 0u, 4u));
        P.cmds.push_back(make_cmd_din(WAIT_DIN, 1u, lat0_bytes >> 4, 0u, PACK_RAW, false, false, false,
                                      256u, 256u, 0u, 16u, 16u, 32u, 32u, 16u, 8u));
        P.emit_layer_packed(ic2, WAIT_DIN, 0u, 0u, 32u, 1u, 2048u, 8u, 8u, 8u, 16u, 8u, 16u, 0u, 0u);
        P.emit_layer_packed(ic1, WAIT_C,   0u, 0u, 32u, 1u, 0u,    8u, 8u, 8u, 16u, 8u, 16u, 2u, lut_c1);
        P.emit_layer_packed(ib0, WAIT_C,   1u, 0u, 8u,  0u, 0u,    8u, 8u, 8u, 16u, 8u, 16u, 2u, lut_b0);
        P.emit_layer_packed(ib1, WAIT_C,   0u, 0u, 8u,  1u, 0u,    8u, 8u, 8u, 16u, 8u, 16u, 2u, lut_b1);
        P.emit_layer_packed(ib2, WAIT_C,   1u, 0u, 8u,  0u, 0u,    8u, 8u, 8u, 16u, 8u, 16u, 0u, 0u);
        P.cmds.push_back(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 2u,
            WTGT_VEC_LUT16_A, l16a, 32u, 0u, WTGT_VEC_LUT16_B, l16b, 32u, 0u));
        P.cmds.push_back(make_cmd_compute(
            WAIT_ALL, COP_VEC_LUT16, 0u, false, 0u, 0u, 0u,
            false, false, false, 0u, false, false, false, 2048u, false, false,
            8u, 16u, 8u, 16u, 8u, 0u, 2048u, 0u, 0u, 0u, 0u, 8u, 8u, 8u, 0u
        ));
        P.emit_layer_packed(ic3, WAIT_C, 0u, 2048u, 8u, 1u, 0u, 16u, 16u, 8u, 16u, 8u, 16u, 2u, lut_c3);
        P.cmds.push_back(make_cmd_dout(WAIT_C, 3u, 0u, 1u, false, 256u, 256u, 0u, 16u, 16u, 16u, 8u, 2048u));
        int rc = finalize_slice("s2_ccfm_up2x_lut16", P, 2048u);
        if (rc != 0) return rc;
    }

    // --- Slice 3: Real enc_output.proj (valid_mask_en=1 mixing 1 & 0 + dense_packed=1 + out_i16=1!) ---
    {
        Gate4SlicePacker P(ctx);
        // Find a 32-token window in real ctx->valid_mask containing BOTH 1s and 0s!
        uint32_t tok_base = 0u;
        for (uint32_t t0 = 0; t0 + 32u <= ctx->valid_mask.size(); t0 += 16u) {
            int ones = 0;
            for (uint32_t k = 0; k < 32u; ++k) ones += (ctx->valid_mask[t0 + k] != 0) ? 1 : 0;
            if (ones > 0 && ones < 32) { tok_base = t0; break; }
        }
        P.r1.resize(32u * 256u, 0);
        std::memcpy(P.r1.data(), ctx->trans_virt + V3Mem::B2_A_MEM_I8 + tok_base * 256u, 32u * 256u);

        uint8_t vm_packed[1056];
        std::memset(vm_packed, 0, sizeof(vm_packed));
        for (size_t t = 0; t < ctx->valid_mask.size() && t < 8448u; ++t) {
            if (ctx->valid_mask[t]) vm_packed[t >> 3] |= static_cast<uint8_t>(1u << (t & 7));
        }
        uint32_t vm_beat = P.append_r0(vm_packed, 1056u);
        int id_ep = lid("decoder.enc_output.proj");
        const HwBenchTileDesc* ep_ts = ctx->layer_tiles.data() + ctx->layers[id_ep].tile_start;

        P.cmds.push_back(make_cmd_load_w(WAIT_ALL, 0u, 1u, WTGT_VALID_MASK, vm_beat, 66u, 0u));
        P.cmds.push_back(make_cmd_din(WAIT_W, 1u, 0u, 0u, PACK_RAW, false, false, true,
                                      256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, 2u, 0u, tok_base));
        // Run tiles 0 & 1 (out_i16=1, ping-pong Pool1 [0]/[2048]) -> 2 * 128 = 256 beats!
        for (uint32_t ti = 0u; ti < 2u; ++ti) {
            const auto& T = ep_ts[ti];
            uint32_t w0_b = P.append_r0(ctx->wgt_virt + T.w0_off, T.w0_bytes);
            uint32_t w1_b = P.append_r0(ctx->wgt_virt + T.w1_off, T.w1_bytes);
            uint32_t pm_b = P.append_r0(ctx->wgt_virt + T.param_off, T.param_bytes);
            uint32_t cb = (ti & 1u) ? 2048u : 0u;
            P.cmds.push_back(make_cmd_load_w(WAIT_C | WAIT_W, 0u, 3u,
                WTGT_WBUF0, w0_b, T.w0_bytes >> 4, 0u,
                WTGT_WBUF1, w1_b, T.w1_bytes >> 4, 0u,
                WTGT_PARAM, pm_b, T.param_bytes >> 4, 0u));
            P.cmds.push_back(make_cmd_compute(
                WAIT_W | (ti == 0u ? WAIT_DIN : 0u), COP_PE_DENSE, 0u, true, 0u, 1u, 0u,
                false, false, false, 0u, false, true, false, 0u, false, false,
                2u, 16u, 2u, 16u, 32u, 0u, cb, 0u, 0u, 0u, 0u, 16u, 2u, 2u, 0u
            ));
            P.cmds.push_back(make_cmd_dout(WAIT_C | WAIT_DOUT, 3u, ti * 128u, 1u, false,
                                           32u, 32u, cb, 16u, 2u, 2u, 4u, 128u));
        }
        int rc = finalize_slice("s3_enc_validmask_proj", P, 256u);
        if (rc != 0) return rc;
    }

    // --- Slice 4: Real enc_score_head + 120-LUT ArgMax20 Reduction (64 real frame_0 tokens -> 16 beats!) ---
    {
        Gate4SlicePacker P(ctx);
        P.r1.resize(64u * 256u, 0);
        std::memcpy(P.r1.data(), ctx->slot_in_virt[0] + V3Mem::B1_SCORE_I8, 64u * 256u);
        int id_es = lid("decoder.enc_score_head");
        const auto& T = ctx->layer_tiles[ctx->layers[id_es].tile_start];
        uint32_t w0_b = P.append_r0(ctx->wgt_virt + T.w0_off, T.w0_bytes);
        uint32_t w1_b = P.append_r0(ctx->wgt_virt + T.w1_off, T.w1_bytes);
        uint32_t pm_b = P.append_r0(ctx->wgt_virt + T.param_off, T.param_bytes);
        P.cmds.push_back(make_cmd_load_w(WAIT_ALL, 0u, 3u,
            WTGT_WBUF0, w0_b, T.w0_bytes >> 4, 0u,
            WTGT_WBUF1, w1_b, T.w1_bytes >> 4, 0u,
            WTGT_PARAM, pm_b, T.param_bytes >> 4, 0u));
        P.cmds.push_back(make_cmd_din(WAIT_W, 1u, 0u, 0u, PACK_RAW, false, false, false,
                                      256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, 4u));
        P.cmds.push_back(make_cmd_compute(
            WAIT_DIN, COP_PE_DENSE, 0u, true, 0u, 1u, 0u,
            false, false, false, 0u, false, true, false, 0u, false, false,
            4u, 16u, 4u, 16u, 32u, 0u, 0u, 0u, 0u, 0u, 0u, 16u, 2u, 2u, 0u
        ));
        P.cmds.push_back(make_cmd_dout(WAIT_C, 3u, 0u, 1u, true, 32u, 32u, 0u, 16u, 2u, 2u, 8u, 256u));
        int rc = finalize_slice("s4_enc_score_argmax20", P, 16u);
        if (rc != 0) return rc;
    }

    // --- Slice 5: Real Decoder On-Chip FFN Pair (linear1 256->1024 dst_ch=64 -> linear2 1024->256 ic=64!) ---
    {
        Gate4SlicePacker P(ctx);
        P.r1.resize(16u * 256u, 0);
        for (uint32_t i = 0; i < 16u * 256u; ++i) P.r1[i] = static_cast<uint8_t>((i * 29 - 41) & 0xFF);
        int id_l1 = lid("decoder.decoder.layers.0.linear1");
        int id_l2 = lid("decoder.decoder.layers.0.linear2");
        uint32_t lut_l1 = P.append_lut8(1, ctx->layers[id_l1].out_scale, ctx->layers[id_l2].in_scale);
        P.cmds.push_back(make_cmd_din(WAIT_ALL, 1u, 0u, 0u, PACK_RAW, false, false, false,
                                      256u, 256u, 0u, 16u, 16u, 16u, 16u, 0u, 1u));
        P.emit_layer_packed(id_l1, WAIT_DIN, 0u, 0u, 16u, 1u, 0u, 64u, 64u, 1u, 16u, 1u, 16u, 2u, lut_l1);
        P.emit_layer_packed(id_l2, WAIT_C,   1u, 0u, 64u, 0u, 0u, 16u, 16u, 1u, 16u, 1u, 16u, 0u, 0u);
        P.cmds.push_back(make_cmd_dout(WAIT_C, 3u, 0u, 0u, false, 256u, 256u, 0u, 16u, 16u, 16u, 1u, 256u));
        int rc = finalize_slice("s5_dec_ffn_pair_1024ch", P, 256u);
        if (rc != 0) return rc;
    }

    // Write gate4_manifest.json (100% compatible with run_v3_xsim_gates.py!)
    {
        std::ofstream mf(out_dir + "/gate4_manifest.json");
        if (!mf) return -403;
        mf << "{\n";
        mf << "  \"isa_version\": \"RTD6_V3.0\",\n";
        mf << "  \"full_model_cmds\": " << ctx->prog_cmds.size() << ",\n";
        mf << "  \"gate1_hazards\": " << ctx->gate1_audit.hazards << ",\n";
        mf << "  \"slices\": [\n";
        for (size_t i = 0; i < manifest_slices.size(); ++i) {
            const auto& S = manifest_slices[i];
            mf << "    {\n";
            mf << "      \"name\": \"" << S.name << "\",\n";
            mf << "      \"cmd_file\": \"" << S.name << "/cmds.bin\",\n";
            mf << "      \"r0_file\": \"" << S.name << "/r0_wgt_lut.bin\",\n";
            mf << "      \"r1_file\": \"" << S.name << "/r1_in.bin\",\n";
            mf << "      \"exp_file\": \"" << S.name << "/exp_out.bin\",\n";
            mf << "      \"cmd_count\": " << S.cmd_count << ",\n";
            mf << "      \"pc_start\": " << S.pc_start << ",\n";
            mf << "      \"pc_end\": " << S.pc_end << ",\n";
            mf << "      \"out_base_sel\": " << S.out_base_sel << ",\n";
            mf << "      \"out_beat_off\": " << S.out_beat_off << ",\n";
            mf << "      \"exp_beats\": " << S.exp_beats << "\n";
            mf << "    }" << (i + 1u < manifest_slices.size() ? "," : "") << "\n";
        }
        mf << "  ]\n}\n";
    }
    return 0;
}

} // anonymous namespace

extern "C" {

// =============================================================================
// 1. Optimized Split-P1 PS Periphery Kernels (ARM64 NEON + OpenMP)
// =============================================================================
RTDETR_API void ps_layernorm_f32(
    const float* __restrict__ x, const float* __restrict__ res,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ out, int num_rows, int dim, float eps
) {
    ps_layernorm_f32_impl(x, res, gamma, beta, out, num_rows, dim, eps, default_omp_threads());
}

RTDETR_API void ps_base2_softmax_f32(const float* __restrict__ in, float* __restrict__ out, int num_rows, int seq_len) {
    ps_base2_softmax_f32_impl(in, out, num_rows, seq_len, default_omp_threads());
}

RTDETR_API void ps_topk_select_f32(
    const float* __restrict__ logits, const uint8_t* __restrict__ valid_mask,
    int num_tokens, int num_classes, int k_sel,
    int32_t* __restrict__ out_indices, int32_t* __restrict__ out_classes, float* __restrict__ out_scores
) {
    ps_topk_select_f32_impl(logits, valid_mask, num_tokens, num_classes, k_sel,
                            out_indices, out_classes, out_scores, default_omp_threads());
}

RTDETR_API void ps_discrete_ms_deform_attn_f32(
    const float* __restrict__ value, const float* __restrict__ sampling_locs,
    const float* __restrict__ attn_weights, float* __restrict__ out,
    int num_queries, int num_heads, int head_dim
) {
    ps_discrete_ms_deform_attn_f32_impl(value, sampling_locs, attn_weights, out,
                                        num_queries, num_heads, head_dim, default_omp_threads());
}

RTDETR_API void ps_mha_qk_pv_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int num_queries, int num_heads, int head_dim
) {
    ps_mha_qk_pv_f32_impl(q, k, v, out, num_queries, num_heads, head_dim, default_omp_threads());
}

RTDETR_API int ps_mmio_poll_mask(volatile uint32_t* reg_ptr, uint32_t mask, uint32_t expect, uint32_t max_iters) {
    for (uint32_t i = 0; i < max_iters; ++i) if (((*reg_ptr) & mask) == expect) return 0;
    return -1;
}

// =============================================================================
// 2. V3.0 Hardware Context Lifecycle (Single rtdetr_accel_0, N=1..3 Slots!)
// =============================================================================
RTDETR_API void* rtdetr_hw_create_v3(
    int use_sim,
    uint64_t accel_base,
    uint8_t* wgt_virt,   uint64_t wgt_phys,   uint32_t wgt_size,   uint32_t wgt_bin_bytes,
    uint8_t* cmd_virt,   uint64_t cmd_phys,   uint32_t cmd_size,
    uint8_t* trans_virt, uint64_t trans_phys, uint32_t trans_size,
    int num_slots,
    uint8_t** slot_in_virts,  const uint64_t* slot_in_physs,  uint32_t slot_in_size,
    uint8_t** slot_out_virts, const uint64_t* slot_out_physs, uint32_t slot_out_size,
    uint32_t wdog_limit
) {
    if (num_slots < 1) num_slots = 1;
    if (num_slots > V3_MAX_SLOTS) num_slots = V3_MAX_SLOTS;
    auto* ctx = new HwEngineCtx();
    ctx->use_sim       = use_sim;
    ctx->wgt_virt      = wgt_virt;
    ctx->wgt_phys      = wgt_phys;
    ctx->wgt_size      = wgt_size;
    ctx->wgt_bin_bytes = (wgt_bin_bytes > 0u) ? wgt_bin_bytes : ((wgt_size > V3Mem::LUT_HEADROOM) ? (wgt_size - V3Mem::LUT_HEADROOM) : wgt_size);
    ctx->num_slots     = num_slots;

    // Bind or allocate cmd/trans/slot buffers (in sim mode, auto-allocate if null!)
    if (cmd_virt && cmd_size >= V3Mem::CMD_BUF_BYTES) {
        ctx->cmd_virt = cmd_virt; ctx->cmd_phys = cmd_phys; ctx->cmd_size = cmd_size;
    } else if (use_sim) {
        ctx->owned_cmd.assign(V3Mem::CMD_BUF_BYTES, 0);
        ctx->cmd_virt = ctx->owned_cmd.data(); ctx->cmd_size = V3Mem::CMD_BUF_BYTES;
    } else {
        std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: cmd_buf ptr=%p size=%u < required %u\n",
                     static_cast<const void*>(cmd_virt), cmd_size, V3Mem::CMD_BUF_BYTES);
        delete ctx; return nullptr;
    }

    if (trans_virt && trans_size >= V3Mem::B2_TOTAL_BYTES) {
        ctx->trans_virt = trans_virt; ctx->trans_phys = trans_phys; ctx->trans_size = trans_size;
    } else if (use_sim) {
        ctx->owned_trans.assign(V3Mem::B2_TOTAL_BYTES, 0);
        ctx->trans_virt = ctx->owned_trans.data(); ctx->trans_size = V3Mem::B2_TOTAL_BYTES;
    } else {
        std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: trans_buf ptr=%p size=%u < required %u\n",
                     static_cast<const void*>(trans_virt), trans_size, V3Mem::B2_TOTAL_BYTES);
        delete ctx; return nullptr;
    }

    ctx->slot_in_size  = (slot_in_size  >= V3Mem::B1_TOTAL_BYTES) ? slot_in_size  : V3Mem::B1_TOTAL_BYTES;
    ctx->slot_out_size = (slot_out_size >= V3Mem::B3_TOTAL_BYTES) ? slot_out_size : V3Mem::B3_TOTAL_BYTES;
    for (int s = 0; s < num_slots; ++s) {
        if (slot_in_virts && slot_in_virts[s] && slot_in_size >= V3Mem::B1_TOTAL_BYTES) {
            ctx->slot_in_virt[s] = slot_in_virts[s];
            ctx->slot_in_phys[s] = slot_in_physs ? slot_in_physs[s] : 0ULL;
        } else if (use_sim) {
            ctx->owned_slot_in[s].assign(V3Mem::B1_TOTAL_BYTES, 0);
            ctx->slot_in_virt[s] = ctx->owned_slot_in[s].data();
        } else {
            std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: slot_in[%d] size=%u < required %u\n",
                         s, slot_in_size, V3Mem::B1_TOTAL_BYTES);
            delete ctx; return nullptr;
        }
        if (slot_out_virts && slot_out_virts[s] && slot_out_size >= V3Mem::B3_TOTAL_BYTES) {
            ctx->slot_out_virt[s] = slot_out_virts[s];
            ctx->slot_out_phys[s] = slot_out_physs ? slot_out_physs[s] : 0ULL;
        } else if (use_sim) {
            ctx->owned_slot_out[s].assign(V3Mem::B3_TOTAL_BYTES, 0);
            ctx->slot_out_virt[s] = ctx->owned_slot_out[s].data();
        } else {
            std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: slot_out[%d] size=%u < required %u\n",
                         s, slot_out_size, V3Mem::B3_TOTAL_BYTES);
            delete ctx; return nullptr;
        }
        ctx->arenas[s].ensure_allocated();
    }

    if (use_sim) {
        ctx->sim = new SimStateV3();
        return ctx;
    }
#ifdef __linux__
    ctx->mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (ctx->mem_fd < 0) {
        std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: open(/dev/mem) errno=%d (%s)\n",
                     errno, std::strerror(errno));
        delete ctx; return nullptr;
    }
    void* p = mmap(nullptr, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->mem_fd, static_cast<off_t>(accel_base));
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: mmap(0x%llx) errno=%d (%s)\n",
                     static_cast<unsigned long long>(accel_base), errno, std::strerror(errno));
        delete ctx; return nullptr;
    }
    ctx->accel_reg = reinterpret_cast<volatile uint32_t*>(p);
    uint32_t got_id = ctx->rd(REG_IP_ID);
    if (got_id != IP_ID_VAL) {
        std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: REG_IP_ID=0x%08x != expected 0x%08x at 0x%llx\n",
                     got_id, IP_ID_VAL, static_cast<unsigned long long>(accel_base));
        delete ctx; return nullptr;
    }
    ctx->wr(REG_WDOG_LIMIT, (wdog_limit > 0u) ? wdog_limit : 250000000u); // 1.0s @ 250 MHz default
    ctx->quiesce_and_soft_reset();
    // Clean & invalidate all CMA slots ONCE at startup so PL-written regions have 0 dirty cache lines
    const int init_omp = default_omp_threads();
    for (int s = 0; s < ctx->num_slots; ++s) {
        dcache_clean_inv_range(ctx->slot_in_virt[s], ctx->slot_in_size, init_omp);
        dcache_clean_inv_range(ctx->slot_out_virt[s], ctx->slot_out_size, init_omp);
    }
    return ctx;
#else
    (void)accel_base; (void)wdog_limit;
    std::fprintf(stderr, "[V3.0] rtdetr_hw_create_v3 failed: real HW mode requires Linux /dev/mem\n");
    delete ctx;
    return nullptr;
#endif
}

// Backward-compatible V2.5-style sim factory (auto-allocates V3.0 3-slot sim buffers!)
RTDETR_API void* rtdetr_hw_create(
    int use_sim,
    uint64_t accel_base, uint64_t dma_wgt_base, uint64_t dma_data_base,
    uint8_t* wgt_virt, uint64_t wgt_phys, uint32_t wgt_size,
    uint8_t* in_virt,  uint64_t in_phys,  uint32_t in_size,
    uint8_t* out_virt, uint64_t out_phys, uint32_t out_size,
    uint8_t* id_prm_virt, uint64_t id_prm_phys
) {
    (void)dma_wgt_base; (void)dma_data_base; (void)in_virt; (void)in_phys; (void)in_size;
    (void)out_virt; (void)out_phys; (void)out_size; (void)id_prm_virt; (void)id_prm_phys;
    return rtdetr_hw_create_v3(
        use_sim, accel_base,
        wgt_virt, wgt_phys, wgt_size, 0u,
        nullptr, 0ULL, 0u,
        nullptr, 0ULL, 0u,
        3, nullptr, nullptr, 0u, nullptr, nullptr, 0u, 250000000u
    );
}

RTDETR_API void rtdetr_hw_destroy(void* handle) {
    delete reinterpret_cast<HwEngineCtx*>(handle);
}

RTDETR_API int rtdetr_hw_set_model_meta(
    void* handle,
    const HwLayerMetaDesc* layers, int num_layers, const char** layer_names,
    const HwBenchTileDesc* tiles, int num_tiles,
    const float* anchors, int anchor_floats, const uint8_t* valid_mask, int n_tokens
) {
    auto* ctx = reinterpret_cast<HwEngineCtx*>(handle);
    if (!ctx || !layers || num_layers <= 0 || !tiles || num_tiles <= 0) return -310;
    ctx->layers.assign(layers, layers + num_layers);
    ctx->layer_tiles.assign(tiles, tiles + num_tiles);
    ctx->name_to_id.clear();
    for (int i = 0; i < num_layers; ++i) ctx->name_to_id[layer_names[i]] = i;
    ctx->anchors.assign(anchors, anchors + anchor_floats);
    ctx->valid_mask.assign(valid_mask, valid_mask + n_tokens);

    // Build static LUT pool inside BASE0 headroom & compile full V3.0 command stream!
    ctx->lut_pool.init(ctx->wgt_virt, ctx->wgt_bin_bytes, ctx->wgt_size);
    uint32_t vm_beat = ctx->lut_pool.add_valid_mask(ctx->valid_mask.data(), n_tokens);
    if (vm_beat == 0xFFFFFFFFu) return -311;

    V3ProgramBuilder pb(ctx->layers, ctx->layer_tiles, ctx->name_to_id, ctx->lut_pool, vm_beat);
    int rc = pb.compile_all();
    if (rc != 0) return rc;

    ctx->prog_cmds   = std::move(pb.cmds);
    ctx->segs        = std::move(pb.segs);
    ctx->bb_slices   = std::move(pb.bb_slices);
    ctx->ccfm_slices = std::move(pb.ccfm_slices);

    // Gate 1 Static Hazard Audit on full 42 segments AND all preemptible BB/CCFM micro-slices (MUST be 0 hazards!)
    uint32_t lims[4] = {ctx->wgt_size, ctx->slot_in_size, ctx->trans_size, ctx->slot_out_size};
    ctx->gate1_audit = audit_v3_program(ctx->prog_cmds, ctx->segs, lims, false);
    auto check_slices = [&](const std::vector<V3SegRange>& sl, int parent_seg, const char* tag) {
        if (sl.empty() || sl.front().pc_start != ctx->segs[parent_seg].pc_start ||
            sl.back().pc_end != ctx->segs[parent_seg].pc_end) {
            ctx->gate1_audit.add_err(ctx->segs[parent_seg].pc_start, std::string(tag) + " slices do not cover parent segment");
        }
        for (size_t k = 1u; k < sl.size(); ++k) {
            if (sl[k].pc_start != sl[k - 1u].pc_end + 1u) {
                ctx->gate1_audit.add_err(sl[k].pc_start, std::string(tag) + " slices non-contiguous");
            }
        }
        V3AuditResult sa = audit_v3_program(ctx->prog_cmds, sl, lims, true);
        for (const auto& m : sa.messages) ctx->gate1_audit.add_err(0u, std::string(tag) + ": " + m);
    };
    check_slices(ctx->bb_slices,   SEG_BACKBONE_ENCPROJ, "BB_SLICE");
    check_slices(ctx->ccfm_slices, SEG_CCFM_ENC_VALPROJ, "CCFM_SLICE");
    if (ctx->gate1_audit.hazards != 0) {
        for (const auto& m : ctx->gate1_audit.messages) {
            std::fprintf(stderr, "[Gate1 HAZARD] %s\n", m.c_str());
        }
        return -312;
    }

    // Flush BASE0 (weights + static LUTs) ONCE to PoC and upload u_cmd_bram ONCE!
    if (ctx->use_sim == 0) {
        dcache_clean_range(ctx->wgt_virt, ctx->wgt_bin_bytes + ctx->lut_pool.used_bytes() + 64u);
    }
    rc = ctx->upload_cmd_bram(ctx->prog_cmds.data(), static_cast<uint32_t>(ctx->prog_cmds.size()));
    if (rc != 0) return rc;
    ctx->program_loaded = true;
    return 0;
}

RTDETR_API void rtdetr_hw_get_v3_info(void* handle, HwV3EngineInfo* out_info) {
    if (!out_info) return;
    std::memset(out_info, 0, sizeof(HwV3EngineInfo));
    out_info->ip_id              = IP_ID_VAL;
    out_info->req_trans_bytes    = V3Mem::B2_TOTAL_BYTES;
    out_info->req_slot_in_bytes  = V3Mem::B1_TOTAL_BYTES;
    out_info->req_slot_out_bytes = V3Mem::B3_TOTAL_BYTES;
    out_info->req_cmd_bytes      = V3Mem::CMD_BUF_BYTES;
    if (!handle) return;
    auto* ctx = reinterpret_cast<HwEngineCtx*>(handle);
    out_info->ip_id          = ctx->use_sim ? IP_ID_VAL : ctx->rd(REG_IP_ID);
    out_info->num_slots      = static_cast<uint32_t>(ctx->num_slots);
    out_info->total_cmds     = static_cast<uint32_t>(ctx->prog_cmds.size());
    out_info->num_segments   = static_cast<uint32_t>(ctx->segs.size());
    out_info->lut_pool_bytes = ctx->lut_pool.used_bytes();
    out_info->gate1_hazards  = ctx->gate1_audit.hazards;
}

RTDETR_API int rtdetr_hw_self_test_v3(void* handle) {
    auto* ctx = reinterpret_cast<HwEngineCtx*>(handle);
    return ctx ? ctx->run_self_test_v3() : -70;
}

// =============================================================================
// 3. Pure PL Segment Topological Benchmark (Runs Backbone + CCFM + Score on PL!)
// =============================================================================
RTDETR_API void rtdetr_hw_bench_frame(void* handle, HwBenchStats* out_stats) {
    auto* ctx = reinterpret_cast<HwEngineCtx*>(handle);
    if (!ctx || !out_stats) return;
    double t0 = now_ms();
    uint64_t cyc = 0;
    double ms = 0.0;
    int rc = 0;
    const int bench_segs[3] = {SEG_BACKBONE_ENCPROJ, SEG_CCFM_ENC_VALPROJ, SEG_ENC_SCORE_ARGMAX};
    for (int i = 0; i < 3 && rc == 0; ++i) {
        rc = ctx->exec_segment(0, bench_segs[i], cyc, ms, default_omp_threads());
    }
    out_stats->hw_total_cycles = cyc;
    out_stats->wall_ms = now_ms() - t0;
    out_stats->status = rc;
}

// =============================================================================
// 4. V3.0 Single-Frame & N=3 (with N=2 Fallback) Ring-Buffer Pipelined Inference
// =============================================================================
static inline bool v3_profile_enabled() {
    const char* v = std::getenv("RTDETR_PROFILE");
    return (v && v[0] != '\0' && v[0] != '0');
}

RTDETR_API void rtdetr_hw_infer_frame(
    void* handle,
    const int8_t* img_i8_nhwc,
    float* out_logits,
    float* out_boxes,
    HwInferStats* out_stats
) {
    auto* ctx = reinterpret_cast<HwEngineCtx*>(handle);
    HwInferStats st{};
    FrameProfileV3 prof{};
    run_single_frame_v3(ctx, 0, img_i8_nhwc, out_logits, out_boxes, st, default_omp_threads(), 0, &prof);
    if (ctx && ctx->use_sim == 0 && v3_profile_enabled()) {
        std::printf(
            "[V3 PROF 1F] wall=%.1f | PL=%.1f(bb=%.1f lfm=%.1f ccfm=%.1f sc=%.1f dec=%.1f) | "
            "IO=%.1f(rgb=%.1f ep_inv=%.1f val_inv=%.1f dq=%.1f du=%.1f) | "
            "PS=%.1f(lfm=%.1f norm=%.1f top=%.1f mha=%.1f def=%.1f ln=%.1f)\n",
            st.total_wall_ms, st.pl_compute_ms, prof.pl_bb, prof.pl_lfm, prof.pl_ccfm, prof.pl_sc, prof.pl_dec,
            st.im2col_ms, prof.io_rgb, prof.io_ep_inv, prof.io_val_inv, prof.io_dq, prof.io_du,
            st.ps_ops_ms, prof.ps_lfm, prof.ps_norm, prof.ps_top, prof.ps_mha, prof.ps_def, prof.ps_ln
        );
        std::fflush(stdout);
    }
    if (out_stats) *out_stats = st;
}

RTDETR_API int rtdetr_hw_infer_batch_pipelined(
    void* handle,
    const int8_t* imgs_i8_batch,
    int num_frames,
    float* out_logits_batch,
    float* out_boxes_batch,
    HwInferStats* out_frame_stats,
    double* out_batch_wall_ms,
    uint64_t* out_batch_hw_cycles
) {
    auto* ctx = reinterpret_cast<HwEngineCtx*>(handle);
    if (!ctx || num_frames <= 0) {
        if (out_batch_wall_ms) *out_batch_wall_ms = 0.0;
        if (out_batch_hw_cycles) *out_batch_hw_cycles = 0u;
        return 0;
    }

    const size_t img_stride = 640u * 640u * 3u;
    const size_t log_stride = 100u * 20u;
    const size_t box_stride = 100u * 4u;

    const int n_workers = std::min(ctx->num_slots, num_frames);
    if (n_workers <= 1) {
        double t0 = now_ms();
        uint64_t total_cyc = 0;
        int first_err = 0;
        for (int fi = 0; fi < num_frames; ++fi) {
            HwInferStats st{};
            run_single_frame_v3(
                ctx, 0,
                imgs_i8_batch + static_cast<size_t>(fi) * img_stride,
                out_logits_batch + static_cast<size_t>(fi) * log_stride,
                out_boxes_batch  + static_cast<size_t>(fi) * box_stride,
                st, default_omp_threads()
            );
            if (out_frame_stats) out_frame_stats[fi] = st;
            total_cyc += st.hw_total_cycles;
            if (st.status != 0 && first_err == 0) first_err = st.status;
        }
        if (out_batch_wall_ms) *out_batch_wall_ms = now_ms() - t0;
        if (out_batch_hw_cycles) *out_batch_hw_cycles = total_cyc;
        return first_err;
    }

    // Reverted 3x4 libgomp oversubscription: use 1 thread per worker when n_workers >= 3 (0 libgomp spin pools!)
    const int worker_omp = std::max(1, default_omp_threads() / n_workers);
    std::vector<HwInferStats> local_stats(static_cast<size_t>(num_frames));
    std::vector<FrameProfileV3> local_profs(static_cast<size_t>(num_frames));
    std::atomic<int> next_frame{0};
    std::atomic<int> first_err{0};

    double t0 = now_ms();
    auto worker_fn = [&](int slot_id) {
        while (true) {
            if (first_err.load(std::memory_order_relaxed) != 0) break;
            int fi = next_frame.fetch_add(1, std::memory_order_relaxed);
            if (fi >= num_frames) break;
            HwInferStats st{};
            FrameProfileV3 pr{};
            run_single_frame_v3(
                ctx, slot_id,
                imgs_i8_batch + static_cast<size_t>(fi) * img_stride,
                out_logits_batch + static_cast<size_t>(fi) * log_stride,
                out_boxes_batch  + static_cast<size_t>(fi) * box_stride,
                st, worker_omp, static_cast<uint64_t>(fi), &pr, true
            );
            local_stats[static_cast<size_t>(fi)] = st;
            local_profs[static_cast<size_t>(fi)] = pr;
            if (st.status != 0) {
                int expected = 0;
                first_err.compare_exchange_strong(expected, st.status);
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_workers));
    for (int w = 0; w < n_workers; ++w) workers.emplace_back(worker_fn, w);
    for (auto& th : workers) th.join();
    double batch_ms = now_ms() - t0;

    uint64_t total_cyc = 0;
    double sum_pl = 0, sum_wait = 0, sum_io = 0, sum_ps = 0, sum_lat = 0;
    FrameProfileV3 avg{};
    for (int i = 0; i < num_frames; ++i) {
        const auto& s = local_stats[static_cast<size_t>(i)];
        const auto& p = local_profs[static_cast<size_t>(i)];
        total_cyc += s.hw_total_cycles;
        sum_pl += s.pl_compute_ms; sum_wait += p.pl_wait; sum_io += s.im2col_ms;
        sum_ps += s.ps_ops_ms; sum_lat += s.total_wall_ms;
        avg.io_rgb += p.io_rgb; avg.io_ep_inv += p.io_ep_inv; avg.io_val_inv += p.io_val_inv;
        avg.io_dq += p.io_dq; avg.io_du += p.io_du;
        avg.ps_lfm += p.ps_lfm; avg.ps_norm += p.ps_norm; avg.ps_top += p.ps_top;
        avg.ps_mha += p.ps_mha; avg.ps_def += p.ps_def; avg.ps_ln += p.ps_ln;
        if (out_frame_stats) out_frame_stats[i] = s;
    }
    if (ctx->use_sim == 0 && v3_profile_enabled()) {
        const double inv_n = 1.0 / static_cast<double>(num_frames);
        std::printf(
            "[V3 PROF N=%d] wall/f=%.1fms (PL_util=%.1f%%) | avg_lat=%.1f = PL_exec(%.1f) + PL_wait(%.1f) + IO(%.1f) + PS(%.1f)\n"
            "  avg_IO(rgb=%.1f ep_inv=%.1f val_inv=%.1f dq=%.1f du=%.1f) | "
            "avg_PS(lfm=%.1f norm=%.1f top=%.1f mha=%.1f def=%.1f ln=%.1f)\n",
            n_workers, batch_ms * inv_n, (batch_ms > 0.0) ? (100.0 * sum_pl / batch_ms) : 0.0,
            sum_lat * inv_n, sum_pl * inv_n, sum_wait * inv_n, sum_io * inv_n, sum_ps * inv_n,
            avg.io_rgb * inv_n, avg.io_ep_inv * inv_n, avg.io_val_inv * inv_n, avg.io_dq * inv_n, avg.io_du * inv_n,
            avg.ps_lfm * inv_n, avg.ps_norm * inv_n, avg.ps_top * inv_n, avg.ps_mha * inv_n, avg.ps_def * inv_n, avg.ps_ln * inv_n
        );
        std::fflush(stdout);
    }
    if (out_batch_wall_ms) *out_batch_wall_ms = batch_ms;
    if (out_batch_hw_cycles) *out_batch_hw_cycles = total_cyc;
    return first_err.load();
}

// =============================================================================
// 5. Gate 4 Real-Weight Golden Vector Package Exporter
// =============================================================================
RTDETR_API int rtdetr_hw_export_gate4_vectors(
    void* handle,
    const int8_t* frame0_rgb_i8,
    const char* out_dir
) {
    return export_gate4_vectors_impl(reinterpret_cast<HwEngineCtx*>(handle), frame0_rgb_i8, out_dir);
}

} // extern "C"
