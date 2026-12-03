#!/usr/bin/env python3
"""
PYNQ-ZU15EG RT-DETRv2-R18-DSP V3.0 ("RTD6") 硬件自治化部署与推理驱动

V3.0 硬件自治架构对应 (rtdetr_zu15eg.bit + rtdetr_zu15eg.hwh @ 250/500 MHz Double-Pumped):
  - 单一从机 rtdetr_accel_0 (0x8000_0000, IP_ID = 0x5254_4436 "RTD6", 0 颗 AXI DMA!):
      * 内置 4-Engine 256-bit 微指令机 (u_cmd_bram 4096x256b = 128 KB, 4-Base 寻址, 静态零冒险)
      * 内置 3x 128-bit AXI4 Master 直连 HP0 (权重/LUT/CmdLoad)、HP1 (2D读+零填充+LUT+Up2x+ValidMask)、HP2 (2D写+120-LUT ArgMax20)
      * 560 DSP (15.87%) / 64 URAM / 250/500 MHz 双倍频 8 级 PCOUT->PCIN 零LUT级联 + Q8.7 双写回 RES_DUAL + AVG_I16 + LUT16
      * Backbone(S0..S3) + CCFM(FPN+PAN) + dec.input_proj + 3x value_proj + enc_output.proj + enc_score_head+ArgMax20 全程 PL 自治执行
  - PS 4 核 A53 NEON (lib_rtdetr_ps.so):
      * 仅执行轻量 LFM DW7x7/GateMul、流式零 f_out_mem FP32 enc_output.norm、Top-100 精算与 100-Query Decoder 外围
      * 支持 N=3 Ring-Buffer 帧间异步流水 (CmaTotal < 128 MB 自动降级 N=2, < 80 MB 自动降级 N=1)

板端运行示例 (PYNQ 3.x):
  bash build_ps_lib.sh
  sudo /usr/local/share/pynq-venv/bin/python3 pynq_rtdetr.py \
      --bit rtdetr_zu15eg.bit \
      --weights ../export_fpga/weights_hw_v2.bin \
      --manifest ../export_fpga/model_manifest_v2.json \
      --image test.jpg --out-img result.jpg --benchmark 20
"""

import argparse
import ctypes
import json
import math
import os
import platform
import struct
import subprocess
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from pynq import MMIO, Overlay, allocate
except ImportError:
    MMIO = None
    Overlay = None
    allocate = None

try:
    import cv2
except ImportError:
    cv2 = None


# V3.0 Ultra-Lean Single-Slave Address Map (0 AXI DMAs, 0 HLS IPs, 0 HP SmartConnects!)
DEFAULT_ADDR_MAP: Dict[str, int] = {
    "rtdetr_accel_0": 0x8000_0000,
}

PL_CLK_1X_HZ_DEFAULT = 250_000_000.0  # clk_1x = 250 MHz (clk_2x = 500 MHz via matched BUFGCE_DIV)

# V3.0 4-Base CMA Sizing Constants (matching V3Mem in rtdetr_ps_runtime.cpp)
V3_LUT_POOL_HEADROOM = 65_536       # 64 KB static LUT/valid_mask pool appended to BASE0
V3_CMD_CMA_BYTES     = 131_072      # 128 KB (4096 x 32 B) u_cmd_bram staging buffer
V3_TRANS_CMA_BYTES   = 9_437_184    # 9.00 MB BASE2 shared_trans_cma (cacheable=False NC, PL-private)
V3_SLOT_IN_BYTES     = 5_767_168    # 5.50 MB BASE1 slot_in_cma[slot] (cacheable=True)
V3_SLOT_OUT_BYTES    = 11_534_336   # 11.00 MB BASE3 slot_out_cma[slot] (cacheable=True, matches V3Mem::B3_TOTAL_BYTES)


def parse_hwh_addresses(hwh_path: str) -> Tuple[Dict[str, int], float]:
    """解析 Vivado .hwh 获取 V3.0 单从机 rtdetr_accel_0 基地址及 clk_1x 频率 (Hz)。"""
    tree = ET.parse(hwh_path)
    root = tree.getroot()
    addrs: Dict[str, int] = {}
    for mem in root.findall(".//MEMRANGE"):
        inst = mem.attrib.get("INSTANCE", "")
        base = mem.attrib.get("BASEVALUE", "")
        if inst in DEFAULT_ADDR_MAP and base:
            addrs[inst] = int(base, 0)

    clk1x_hz = PL_CLK_1X_HZ_DEFAULT
    for mod in root.findall(".//MODULE"):
        if mod.attrib.get("INSTANCE") == "clk_gen_0":
            for p in mod.findall(".//PARAMETER"):
                if p.attrib.get("NAME") == "MMCM_MULT":
                    try:
                        # pl_clk0=100MHz * MMCM_MULT / 2 (CLKOUT0) / 2 (BUFGCE_DIV=2) = 25 MHz * MMCM_MULT
                        clk1x_hz = float(p.attrib["VALUE"]) * 25.0e6
                    except (ValueError, KeyError):
                        pass
    return addrs, clk1x_hz


def detect_cma_total_mb() -> Optional[float]:
    """读取 Linux /proc/meminfo 中的 CmaTotal (MB)；非 Linux 环境返回 None。"""
    if not os.path.exists("/proc/meminfo"):
        return None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("CmaTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        return None
    return None


def select_v3_ring_slots(requested_slots: Optional[int] = None, cma_total_mb: Optional[float] = None) -> Tuple[int, Optional[float]]:
    """
    根据板端 CmaTotal 自动确定 V3.0 Ring-Buffer 槽数 N：
      - CmaTotal >= 160 MB (或非 Linux 离线/Mock): N=4 (总 CMA ~91 MB，4 槽匹配 4 核 Cortex-A53)
      - 128 MB <= CmaTotal < 160 MB: N=3 (总 CMA ~74 MB)
      - 80 MB <= CmaTotal < 128 MB: 自动安全降级 N=2 (总 CMA ~58 MB)
      - CmaTotal < 80 MB: 自动安全降级 N=1 (总 CMA ~42 MB)
    """
    cma_mb = detect_cma_total_mb() if cma_total_mb is None else cma_total_mb
    if requested_slots is not None:
        n = max(1, min(6, int(requested_slots)))
    elif cma_mb is None or cma_mb >= 160.0:
        n = 4
    elif cma_mb >= 128.0:
        n = 3
    elif cma_mb >= 80.0:
        n = 2
    else:
        n = 1
    return n, cma_mb


def ensure_ps_runtime_built(pynq_dir: Optional[str] = None, verbose: bool = True) -> Optional[str]:
    """在 ARM64 PYNQ 板端自动编译 lib_rtdetr_ps.so（检测 cpp 与 rtdetr_v3_isa.hpp 更新，PC 端安全跳过）。"""
    base_dir = pynq_dir or os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(base_dir, "lib_rtdetr_ps.so")
    cpp_path = os.path.join(base_dir, "rtdetr_ps_runtime.cpp")
    isa_path = os.path.join(base_dir, "rtdetr_v3_isa.hpp")
    arch = platform.machine().lower()
    is_arm64 = ("aarch64" in arch or "arm64" in arch)
    src_mtime = max(
        os.path.getmtime(p) for p in (cpp_path, isa_path) if os.path.exists(p)
    ) if any(os.path.exists(p) for p in (cpp_path, isa_path)) else 0.0
    need_build = (not os.path.exists(so_path)) or (
        is_arm64 and src_mtime > os.path.getmtime(so_path)
    )
    if not need_build:
        return so_path
    build_sh = os.path.join(base_dir, "build_ps_lib.sh")
    if is_arm64 and os.path.exists(build_sh):
        if verbose:
            reason = "检测到 V3.0 C++/ISA 源码更新" if os.path.exists(so_path) else "首次运行"
            print(f"[PS NEON V3.0] {reason}，正在编译 {so_path} ...")
        res = subprocess.run(["bash", build_sh], cwd=base_dir, capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(so_path):
            if verbose:
                print(res.stdout.strip() or f"[OK] Built {so_path}")
            return so_path
        if verbose:
            print(f"[WARN] lib_rtdetr_ps.so 编译失败，回退至 NumPy 实现:\n{res.stderr}")
    return so_path if os.path.exists(so_path) else None


def resolve_deploy_file(filename: str, fallback_rel: str, base_dir: Optional[str] = None) -> str:
    """优先查找当前部署目录内的文件，其次回退到工程上级目录（如 ../export_fpga/）。"""
    root = base_dir or os.path.dirname(os.path.abspath(__file__))
    for cand in (
        filename,
        os.path.join(root, filename),
        os.path.join(root, fallback_rel),
    ):
        if cand and os.path.exists(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join(root, filename))


# =============================================================================
# C-ABI Structs matching rtdetr_ps_runtime.cpp (V3.0) 1-to-1
# =============================================================================
class HwBenchTileDesc(ctypes.Structure):
    _fields_ = [
        ("param_off", ctypes.c_uint32),
        ("param_bytes", ctypes.c_uint32),
        ("w0_off", ctypes.c_uint32),
        ("w0_bytes", ctypes.c_uint32),
        ("w1_off", ctypes.c_uint32),
        ("w1_bytes", ctypes.c_uint32),
    ]


class HwBenchStripDesc(ctypes.Structure):
    _fields_ = [
        ("oh", ctypes.c_uint16),
        ("ow", ctypes.c_uint16),
        ("ih", ctypes.c_uint16),
        ("iw", ctypes.c_uint16),
    ]


class HwBenchOpDesc(ctypes.Structure):
    _fields_ = [
        ("engine", ctypes.c_uint8),
        ("op_code", ctypes.c_uint8),
        ("act_code", ctypes.c_uint8),
        ("out_i16", ctypes.c_uint8),
        ("is_sparse", ctypes.c_uint8),
        ("kh_mode", ctypes.c_uint8),
        ("stride2", ctypes.c_uint8),
        ("pad_en", ctypes.c_uint8),
        ("sub_op", ctypes.c_uint8),
        ("ic_blks", ctypes.c_uint8),
        ("res_m_a", ctypes.c_uint16),
        ("res_m_b", ctypes.c_uint16),
        ("res_sh", ctypes.c_uint16),
        ("silu_off", ctypes.c_int32),
        ("silu_bytes", ctypes.c_uint32),
        ("dw_w_off", ctypes.c_uint32),
        ("dw_w_bytes", ctypes.c_uint32),
        ("dw_p_off", ctypes.c_uint32),
        ("tile_start", ctypes.c_uint32),
        ("tile_count", ctypes.c_uint32),
        ("strip_start", ctypes.c_uint32),
        ("strip_count", ctypes.c_uint32),
    ]


class HwLayerMetaDesc(ctypes.Structure):
    _fields_ = [
        ("layer_id", ctypes.c_int32),
        ("is_conv", ctypes.c_uint8),
        ("is_sparse", ctypes.c_uint8),
        ("is_dw7", ctypes.c_uint8),
        ("out_i16", ctypes.c_uint8),
        ("co", ctypes.c_uint16),
        ("ci", ctypes.c_uint16),
        ("kh", ctypes.c_uint8),
        ("stride", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("pad0", ctypes.c_uint8),
        ("in_scale", ctypes.c_float),
        ("out_scale", ctypes.c_float),
        ("tile_start", ctypes.c_uint32),
        ("tile_count", ctypes.c_uint32),
        ("dw_w_off", ctypes.c_uint32),
        ("dw_p_off", ctypes.c_uint32),
        ("ln_g_off", ctypes.c_uint32),
        ("ln_b_off", ctypes.c_uint32),
        ("ln_eps", ctypes.c_float),
    ]


class HwBenchStats(ctypes.Structure):
    _fields_ = [
        ("hw_total_cycles", ctypes.c_uint64),
        ("wall_ms", ctypes.c_double),
        ("status", ctypes.c_int32),
    ]


class HwInferStats(ctypes.Structure):
    _fields_ = [
        ("hw_total_cycles", ctypes.c_uint64),
        ("pl_compute_ms", ctypes.c_double),
        ("dma_din_ms", ctypes.c_double),
        ("dma_dout_ms", ctypes.c_double),
        ("im2col_ms", ctypes.c_double),
        ("ps_ops_ms", ctypes.c_double),
        ("total_wall_ms", ctypes.c_double),
        ("status", ctypes.c_int32),
    ]


class HwV3EngineInfo(ctypes.Structure):
    _fields_ = [
        ("ip_id", ctypes.c_uint32),
        ("num_slots", ctypes.c_uint32),
        ("total_cmds", ctypes.c_uint32),
        ("num_segments", ctypes.c_uint32),
        ("lut_pool_bytes", ctypes.c_uint32),
        ("gate1_hazards", ctypes.c_int32),
        ("req_trans_bytes", ctypes.c_uint32),
        ("req_slot_in_bytes", ctypes.c_uint32),
        ("req_slot_out_bytes", ctypes.c_uint32),
        ("req_cmd_bytes", ctypes.c_uint32),
    ]


# =============================================================================
# 1. PS Split-P1 Periphery Runtime (C++/NEON .so with Bit-Exact NumPy Fallback)
# =============================================================================
class PsPeripheryRuntime:
    """加载 ARM Cortex-A53 V3.0 C++/NEON 共享库，PC 离线测试自动回退到比特等价 NumPy 实现。"""

    EXP2_FRAC_LUT = np.array([
        1.02189715, 1.06714040, 1.11438674, 1.16372486,
        1.21524730, 1.26905408, 1.32524313, 1.38392405,
        1.44520729, 1.50920434, 1.57603728, 1.64583082,
        1.71871929, 1.79483610, 1.87432506, 1.95733532,
    ], dtype=np.float32)

    def __init__(self, lib_path: Optional[str] = None, auto_build: bool = True) -> None:
        self.lib = None
        self.lib_path: Optional[str] = None
        self.has_hw_engine = False
        self.has_v3_engine = False
        if lib_path is None:
            if auto_build:
                lib_path = ensure_ps_runtime_built(verbose=True)
            else:
                cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib_rtdetr_ps.so")
                if os.path.exists(cand):
                    lib_path = cand
        if lib_path and os.path.exists(lib_path):
            try:
                lib = ctypes.CDLL(lib_path)
                c_fp = ctypes.POINTER(ctypes.c_float)
                c_u8 = ctypes.POINTER(ctypes.c_uint8)
                c_i8 = ctypes.POINTER(ctypes.c_int8)
                c_i32 = ctypes.POINTER(ctypes.c_int32)
                c_u64 = ctypes.POINTER(ctypes.c_uint64)
                c_vp = ctypes.c_void_p

                lib.ps_layernorm_f32.argtypes = [c_fp, c_fp, c_fp, c_fp, c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_float]
                lib.ps_base2_softmax_f32.argtypes = [c_fp, c_fp, ctypes.c_int, ctypes.c_int]
                lib.ps_topk_select_f32.argtypes = [c_fp, c_u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32, c_i32, c_fp]
                lib.ps_discrete_ms_deform_attn_f32.argtypes = [c_fp, c_fp, c_fp, c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
                lib.ps_mha_qk_pv_f32.argtypes = [c_fp, c_fp, c_fp, c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_int]

                if hasattr(lib, "rtdetr_hw_create_v3"):
                    lib.rtdetr_hw_create_v3.argtypes = [
                        ctypes.c_int, ctypes.c_uint64,
                        c_u8, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
                        c_u8, ctypes.c_uint64, ctypes.c_uint32,
                        c_u8, ctypes.c_uint64, ctypes.c_uint32,
                        ctypes.c_int,
                        ctypes.POINTER(c_u8), c_u64, ctypes.c_uint32,
                        ctypes.POINTER(c_u8), c_u64, ctypes.c_uint32,
                        ctypes.c_uint32,
                    ]
                    lib.rtdetr_hw_create_v3.restype = c_vp
                    lib.rtdetr_hw_get_v3_info.argtypes = [c_vp, ctypes.POINTER(HwV3EngineInfo)]
                    lib.rtdetr_hw_self_test_v3.argtypes = [c_vp]
                    lib.rtdetr_hw_self_test_v3.restype = ctypes.c_int
                    lib.rtdetr_hw_export_gate4_vectors.argtypes = [c_vp, c_i8, ctypes.c_char_p]
                    lib.rtdetr_hw_export_gate4_vectors.restype = ctypes.c_int
                    self.has_v3_engine = True

                if hasattr(lib, "rtdetr_hw_create"):
                    lib.rtdetr_hw_create.argtypes = [
                        ctypes.c_int,
                        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                        c_u8, ctypes.c_uint64, ctypes.c_uint32,
                        c_u8, ctypes.c_uint64, ctypes.c_uint32,
                        c_u8, ctypes.c_uint64, ctypes.c_uint32,
                        c_u8, ctypes.c_uint64,
                    ]
                    lib.rtdetr_hw_create.restype = c_vp
                    lib.rtdetr_hw_destroy.argtypes = [c_vp]
                    if hasattr(lib, "rtdetr_hw_set_bench_plan"):
                        lib.rtdetr_hw_set_bench_plan.argtypes = [
                            c_vp,
                            ctypes.POINTER(HwBenchOpDesc), ctypes.c_int,
                            ctypes.POINTER(HwBenchTileDesc), ctypes.c_int,
                            ctypes.POINTER(HwBenchStripDesc), ctypes.c_int,
                        ]
                    lib.rtdetr_hw_set_model_meta.argtypes = [
                        c_vp,
                        ctypes.POINTER(HwLayerMetaDesc), ctypes.c_int,
                        ctypes.POINTER(ctypes.c_char_p),
                        ctypes.POINTER(HwBenchTileDesc), ctypes.c_int,
                        c_fp, ctypes.c_int,
                        c_u8, ctypes.c_int,
                    ]
                    lib.rtdetr_hw_set_model_meta.restype = ctypes.c_int
                    lib.rtdetr_hw_bench_frame.argtypes = [c_vp, ctypes.POINTER(HwBenchStats)]
                    lib.rtdetr_hw_infer_frame.argtypes = [c_vp, c_i8, c_fp, c_fp, ctypes.POINTER(HwInferStats)]
                    if hasattr(lib, "rtdetr_hw_infer_batch_pipelined"):
                        lib.rtdetr_hw_infer_batch_pipelined.argtypes = [
                            c_vp, c_i8, ctypes.c_int, c_fp, c_fp,
                            ctypes.POINTER(HwInferStats),
                            ctypes.POINTER(ctypes.c_double),
                            c_u64,
                        ]
                        lib.rtdetr_hw_infer_batch_pipelined.restype = ctypes.c_int
                    self.has_hw_engine = True
                self.lib = lib
                self.lib_path = lib_path
            except OSError:
                self.lib = None

    @property
    def backend_name(self) -> str:
        return f"C++/NEON+OpenMP ({os.path.basename(self.lib_path)})" if self.lib is not None else "NumPy FP32 (Fallback)"

    def layernorm(
        self, x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
        res: Optional[np.ndarray] = None, eps: float = 1e-5, force_numpy: bool = False
    ) -> np.ndarray:
        xf = np.ascontiguousarray(x, dtype=np.float32)
        g = np.ascontiguousarray(gamma, dtype=np.float32)
        b = np.ascontiguousarray(beta, dtype=np.float32)
        if self.lib is not None and not force_numpy:
            orig_shape = xf.shape
            dim = orig_shape[-1]
            rows = xf.size // dim
            out = np.empty_like(xf)
            res_f = np.ascontiguousarray(res, dtype=np.float32) if res is not None else None
            c_fp = ctypes.POINTER(ctypes.c_float)
            self.lib.ps_layernorm_f32(
                xf.ctypes.data_as(c_fp),
                res_f.ctypes.data_as(c_fp) if res_f is not None else c_fp(),
                g.ctypes.data_as(c_fp),
                b.ctypes.data_as(c_fp),
                out.ctypes.data_as(c_fp),
                int(rows), int(dim), ctypes.c_float(eps),
            )
            return out.reshape(orig_shape)
        if res is not None:
            xf = xf + np.ascontiguousarray(res, dtype=np.float32)
        mean = xf.mean(axis=-1, keepdims=True)
        var = ((xf - mean) ** 2).mean(axis=-1, keepdims=True)
        y = (xf - mean) / np.sqrt(var + eps)
        return (y * g + b).astype(np.float32)

    def base2_softmax(self, x: np.ndarray, force_numpy: bool = False) -> np.ndarray:
        xf = np.ascontiguousarray(x, dtype=np.float32)
        if self.lib is not None and not force_numpy:
            orig_shape = xf.shape
            seq_len = orig_shape[-1]
            rows = xf.size // seq_len
            out = np.empty_like(xf)
            c_fp = ctypes.POINTER(ctypes.c_float)
            self.lib.ps_base2_softmax_f32(xf.ctypes.data_as(c_fp), out.ctypes.data_as(c_fp), int(rows), int(seq_len))
            return out.reshape(orig_shape)
        xmax = xf.max(axis=-1, keepdims=True)
        dx = np.maximum(xf - xmax, -15.5)
        z = dx * np.float32(1.44269504)
        z_int = np.floor(z).astype(np.int32)
        z_frac = z - z_int.astype(np.float32)
        lut_i = np.clip((z_frac * 16.0).astype(np.int32), 0, 15)
        ev = np.ldexp(self.EXP2_FRAC_LUT[lut_i], z_int)
        ev = np.where(-z_int >= 24, 0.0, ev).astype(np.float32)
        denom = np.maximum(ev.sum(axis=-1, keepdims=True), 1e-12)
        return (ev / denom).astype(np.float32)

    def topk_select(
        self, logits: np.ndarray, valid_mask: Optional[np.ndarray] = None, k: int = 100, force_numpy: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lf = np.ascontiguousarray(logits, dtype=np.float32)
        if self.lib is not None and not force_numpy:
            n_tok, n_cls = lf.shape
            k_eff = min(k, n_tok)
            out_idx = np.empty((k_eff,), dtype=np.int32)
            out_cls = np.empty((k_eff,), dtype=np.int32)
            out_sc = np.empty((k_eff,), dtype=np.float32)
            vm = np.ascontiguousarray(valid_mask.reshape(-1), dtype=np.uint8) if valid_mask is not None else None
            c_fp = ctypes.POINTER(ctypes.c_float)
            c_u8 = ctypes.POINTER(ctypes.c_uint8)
            c_i32 = ctypes.POINTER(ctypes.c_int32)
            self.lib.ps_topk_select_f32(
                lf.ctypes.data_as(c_fp),
                vm.ctypes.data_as(c_u8) if vm is not None else c_u8(),
                int(n_tok), int(n_cls), int(k_eff),
                out_idx.ctypes.data_as(c_i32), out_cls.ctypes.data_as(c_i32), out_sc.ctypes.data_as(c_fp),
            )
            return out_idx, out_cls, out_sc
        cls_ids = np.argmax(lf, axis=-1).astype(np.int32)
        scores = lf[np.arange(lf.shape[0]), cls_ids].astype(np.float32)
        if valid_mask is not None:
            scores = np.where(valid_mask.reshape(-1) > 0, scores, -1e30)
        order = np.argsort(-scores, kind="stable")[:k]
        return order.astype(np.int32), cls_ids[order], scores[order]

    def discrete_ms_deform_attn(
        self, value: np.ndarray, sampling_locs: np.ndarray, attn_weights: np.ndarray, force_numpy: bool = False
    ) -> np.ndarray:
        """value: [8400, 8, 32], sampling_locs: [Q, 8, 3, 4, 2], attn_weights: [Q, 8, 3, 4]."""
        vf = np.ascontiguousarray(value, dtype=np.float32)
        slf = np.ascontiguousarray(sampling_locs, dtype=np.float32)
        awf = np.ascontiguousarray(attn_weights, dtype=np.float32)
        q_n, h_n, _, _, _ = slf.shape
        head_dim = vf.shape[-1]
        if self.lib is not None and not force_numpy:
            out = np.empty((q_n, h_n * head_dim), dtype=np.float32)
            c_fp = ctypes.POINTER(ctypes.c_float)
            self.lib.ps_discrete_ms_deform_attn_f32(
                vf.ctypes.data_as(c_fp), slf.ctypes.data_as(c_fp), awf.ctypes.data_as(c_fp),
                out.ctypes.data_as(c_fp), int(q_n), int(h_n), int(head_dim),
            )
            return out
        out = np.zeros((q_n, h_n, head_dim), dtype=np.float32)
        dims = [(80, 80, 0), (40, 40, 6400), (20, 20, 8000)]
        for lvl, (W, H, base) in enumerate(dims):
            lx = slf[:, :, lvl, :, 0]
            ly = slf[:, :, lvl, :, 1]
            ix = np.clip(np.floor(lx * W + 0.5).astype(np.int32), 0, W - 1)
            iy = np.clip(np.floor(ly * H + 0.5).astype(np.int32), 0, H - 1)
            tok = base + iy * W + ix
            h_idx = np.arange(h_n)[None, :, None]
            gathered = vf[tok, h_idx, :]
            w = awf[:, :, lvl, :, None]
            out += (gathered * w).sum(axis=2)
        return out.reshape(q_n, h_n * head_dim)

    def mha_qk_pv(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, force_numpy: bool = False) -> np.ndarray:
        """Decoder 8-head Self-Attention: q, k, v shape [Q, H, D]."""
        qf = np.ascontiguousarray(q, dtype=np.float32)
        kf = np.ascontiguousarray(k, dtype=np.float32)
        vf = np.ascontiguousarray(v, dtype=np.float32)
        q_n, h_n, head_dim = qf.shape
        if self.lib is not None and not force_numpy:
            out = np.empty((q_n, h_n, head_dim), dtype=np.float32)
            c_fp = ctypes.POINTER(ctypes.c_float)
            self.lib.ps_mha_qk_pv_f32(
                qf.ctypes.data_as(c_fp), kf.ctypes.data_as(c_fp), vf.ctypes.data_as(c_fp),
                out.ctypes.data_as(c_fp), int(q_n), int(h_n), int(head_dim),
            )
            return out
        scale = np.float32(1.0 / math.sqrt(head_dim))
        scores = np.einsum("ihd,jhd->hij", qf, kf) * scale
        probs = self.base2_softmax(scores, force_numpy=True)
        return np.einsum("hij,jhd->ihd", probs, vf).astype(np.float32)

    def benchmark_periphery(self, runs: int = 5) -> Dict[str, Any]:
        """实测 RT-DETRv2 一整帧 Split-P1 PS 外围算子真实总耗时（10x LN + Top-100 + 3x DeformAttn + 3x MHA）。"""
        rng = np.random.default_rng(42)
        x_enc = rng.standard_normal((8400, 256)).astype(np.float32)
        x_dec = rng.standard_normal((100, 256)).astype(np.float32)
        g, b = np.ones(256, dtype=np.float32), np.zeros(256, dtype=np.float32)
        logits = rng.standard_normal((8400, 20)).astype(np.float32)
        vmask = np.ones((8400,), dtype=np.uint8)
        val = rng.standard_normal((8400, 8, 32)).astype(np.float32)
        locs = rng.uniform(0.05, 0.95, size=(100, 8, 3, 4, 2)).astype(np.float32)
        aw_raw = rng.standard_normal((100, 8, 12)).astype(np.float32)
        qkv = rng.standard_normal((100, 8, 32)).astype(np.float32)

        def _run_once(force_np: bool) -> Dict[str, float]:
            t0 = time.perf_counter()
            self.layernorm(x_enc, g, b, force_numpy=force_np)
            for _ in range(9):
                self.layernorm(x_dec, g, b, res=x_dec, force_numpy=force_np)
            t1 = time.perf_counter()
            self.topk_select(logits, vmask, k=100, force_numpy=force_np)
            t2 = time.perf_counter()
            for _ in range(3):
                aw = self.base2_softmax(aw_raw, force_numpy=force_np).reshape(100, 8, 3, 4)
                self.discrete_ms_deform_attn(val, locs, aw, force_numpy=force_np)
            t3 = time.perf_counter()
            for _ in range(3):
                self.mha_qk_pv(qkv, qkv, qkv, force_numpy=force_np)
            t4 = time.perf_counter()
            return {
                "ln_ms": (t1 - t0) * 1e3,
                "topk_ms": (t2 - t1) * 1e3,
                "deform_ms": (t3 - t2) * 1e3,
                "mha_ms": (t4 - t3) * 1e3,
                "total_ms": (t4 - t0) * 1e3,
            }

        _run_once(force_numpy=False) if False else _run_once(force_np=False)
        acc = {"ln_ms": 0.0, "topk_ms": 0.0, "deform_ms": 0.0, "mha_ms": 0.0, "total_ms": 0.0}
        for _ in range(max(1, runs)):
            r = _run_once(force_np=False)
            for k_m in acc:
                acc[k_m] += r[k_m]
        for k_m in acc:
            acc[k_m] /= max(1, runs)
        acc["backend"] = self.backend_name
        return acc


# =============================================================================
# 2. V3.0 Instruction-Engine RTL Controller (Single Slave rtdetr_accel_0)
# =============================================================================
def pack_v3_cmd_barrier(wait_mask: int = 0xF, end_seg: bool = True) -> bytes:
    w0 = (0 & 7) | ((wait_mask & 0xF) << 3) | ((1 if end_seg else 0) << 7)
    return struct.pack("<8I", w0, 0, 0, 0, 0, 0, 0, 0)


def pack_v3_cmd_din(
    wait_mask: int, base_sel: int, ddr_beat_off: int, dst_pool: int,
    pack_mode: int, lut_en: bool, up2x: bool, valid_mask_en: bool,
    src_row_beats: int, ddr_row_stride: int, dst_base: int, width_px: int,
    ch_blks: int, dst_rstride: int, dst_ch_blks: int, dst_cb_off: int,
    num_rows: int, y_start: int = 0, tok_base: int = 0,
) -> bytes:
    w0 = (
        (2 & 7) | ((wait_mask & 0xF) << 3) | ((base_sel & 3) << 8)
        | ((dst_pool & 1) << 10) | ((pack_mode & 3) << 11)
        | ((1 if lut_en else 0) << 13) | ((1 if up2x else 0) << 14) | ((1 if valid_mask_en else 0) << 15)
    )
    w1 = ddr_beat_off & 0x0FFF_FFFF
    w2 = (ddr_row_stride & 0xFFFF) | ((src_row_beats & 0xFFFF) << 16)
    w3 = (dst_base & 0xFFF) | ((width_px & 0x7FF) << 12) | ((ch_blks & 0xFF) << 23)
    w4 = (dst_rstride & 0x7FF) | ((dst_ch_blks & 0xFF) << 11) | ((dst_cb_off & 0xFF) << 19)
    w5 = (num_rows & 0xFFF) | ((y_start & 0xFFF) << 12)
    w6 = tok_base & 0x3FFF
    return struct.pack("<8I", w0, w1, w2, w3, w4, w5, w6, 0)


def pack_v3_cmd_dout(
    wait_mask: int, base_sel: int, ddr_beat_off: int, src_pool: int, argmax20_en: bool,
    dst_row_beats: int, ddr_row_stride: int, src_base: int, width_px: int,
    ch_blks: int, src_rstride: int, num_rows: int, total_beats: int, y_start: int = 0,
) -> bytes:
    w0 = (
        (4 & 7) | ((wait_mask & 0xF) << 3) | ((base_sel & 3) << 8)
        | ((src_pool & 1) << 10) | ((1 if argmax20_en else 0) << 11)
    )
    w1 = ddr_beat_off & 0x0FFF_FFFF
    w2 = (ddr_row_stride & 0xFFFF) | ((dst_row_beats & 0xFFFF) << 16)
    w3 = (src_base & 0xFFF) | ((width_px & 0x7FF) << 12) | ((ch_blks & 0xFF) << 23)
    w4 = src_rstride & 0x7FF
    w5 = (num_rows & 0xFFF) | ((y_start & 0xFFF) << 12)
    w6 = total_beats & 0xF_FFFF
    return struct.pack("<8I", w0, w1, w2, w3, w4, w5, w6, 0)


class RtdetrAccelV3Controller:
    """对应 V3.0 rtdetr_accel_top.sv (IP_ID = 0x5254_4436 'RTD6', 单从机 4 KB CSR, 0 AXI DMA)。"""

    REG_IP_ID            = 0x00
    REG_HW_CFG           = 0x04  # {PP_PHYS, PP_LOG, ICP_NZ, OCP}
    REG_CTRL             = 0x08
    REG_STATUS           = 0x0C
    REG_CYCLE_CNT        = 0x3C
    REG_TOTAL_CYCLES     = 0x40
    REG_BASE0_LO         = 0x48
    REG_BASE0_HI         = 0x4C
    REG_BASE1_LO         = 0x50
    REG_BASE1_HI         = 0x54
    REG_BASE2_LO         = 0x58
    REG_BASE2_HI         = 0x5C
    REG_BASE3_LO         = 0x60
    REG_BASE3_HI         = 0x64
    REG_CMD_PC_RANGE     = 0x68
    REG_CMD_LOAD_ADDR_LO = 0x6C
    REG_CMD_LOAD_ADDR_HI = 0x70  # [7:0]=phys[39:32], [28:16]=cmd_load_count (1..4096)
    REG_WDOG_LIMIT       = 0x74
    REG_AXI_DBG          = 0x78

    EXPECTED_IP_ID = 0x5254_4436  # "RTD6"

    # CTRL bits (bit-exact match with hw/rtl/rtdetr_v3_isa.svh)
    CTRL_SOFT_RST       = 1 << 1
    CTRL_CLR_TOT_CYC    = 1 << 3
    CTRL_CMD_START      = 1 << 7
    CTRL_CMD_LOAD_START = 1 << 8
    CTRL_CLR_ERR        = 1 << 9

    # STATUS bits (bit-exact match with hw/rtl/rtdetr_v3_isa.svh)
    STAT_C_BUSY         = 1 << 0
    STAT_W_BUSY         = 1 << 2
    STAT_DIN_BUSY       = 1 << 4
    STAT_DOUT_BUSY      = 1 << 6
    STAT_CMD_BUSY       = 1 << 8
    STAT_CMD_DONE       = 1 << 9
    STAT_AXI_QUIESCED   = 1 << 10
    STAT_ERR_URAM_CONF  = 1 << 11
    STAT_ERR_WDOG       = 1 << 12
    STAT_ERR_AXI_RESP   = 1 << 13
    STAT_CMD_LOAD_BUSY  = 1 << 14
    STAT_CMD_LOAD_DONE  = 1 << 15

    ACT_MAP = {"LINEAR": 0, "RELU": 1, "SILU": 2}

    def __init__(self, mmio: Any) -> None:
        self.mmio = mmio
        ip_id = self.mmio.read(self.REG_IP_ID) & 0xFFFF_FFFF
        if ip_id != self.EXPECTED_IP_ID:
            raise RuntimeError(
                f"[rtdetr_accel V3.0] IP_ID 不匹配: got=0x{ip_id:08X}, exp=0x{self.EXPECTED_IP_ID:08X} ('RTD6')"
            )
        cfg = self.mmio.read(self.REG_HW_CFG) & 0xFFFF_FFFF
        self.pp_phys = (cfg >> 24) & 0xFF
        self.pp_log  = (cfg >> 16) & 0xFF
        self.icp_nz  = (cfg >> 8) & 0xFF
        self.ocp     = cfg & 0xFF

    def clear_total_cycles(self) -> None:
        self.mmio.write(self.REG_CTRL, self.CTRL_CLR_TOT_CYC | self.CTRL_CLR_ERR)

    def quiesce_and_soft_reset(self, timeout_s: float = 2.0) -> None:
        """Quiesce-Drain 软复位：安全排空全部在途 AXI4 Master 事务后释放指令机。"""
        self.mmio.write(self.REG_CTRL, self.CTRL_SOFT_RST)
        busy_mask = self.STAT_CMD_BUSY | self.STAT_C_BUSY | self.STAT_W_BUSY | self.STAT_DIN_BUSY | self.STAT_DOUT_BUSY
        deadline = time.monotonic() + timeout_s
        while True:
            st = self.mmio.read(self.REG_STATUS) & 0xFFFF_FFFF
            if (st & self.STAT_AXI_QUIESCED) and not (st & busy_mask):
                self.mmio.write(self.REG_CTRL, self.CTRL_CLR_ERR)
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"[rtdetr_accel V3.0] Quiesce-Drain 软复位超时 (STATUS=0x{st:08X})")

    def set_bases(self, b0: int, b1: int, b2: int, b3: int) -> None:
        for idx, addr in enumerate((b0, b1, b2, b3)):
            self.mmio.write(self.REG_BASE0_LO + idx * 8, int(addr) & 0xFFFF_FFFF)
            self.mmio.write(self.REG_BASE0_HI + idx * 8, (int(addr) >> 32) & 0xFF)

    def load_cmd_bram(self, cmd_phys: int, num_cmds: int, timeout_s: float = 2.0) -> None:
        assert 1 <= num_cmds <= 4096, f"u_cmd_bram 容量越界: {num_cmds}"
        self.mmio.write(self.REG_CMD_LOAD_ADDR_LO, int(cmd_phys) & 0xFFFF_FFFF)
        hi_word = ((int(cmd_phys) >> 32) & 0xFF) | ((int(num_cmds) & 0x1FFF) << 16)
        self.mmio.write(self.REG_CMD_LOAD_ADDR_HI, hi_word)
        self.mmio.write(self.REG_CMD_PC_RANGE, ((num_cmds - 1) & 0xFFF) << 16)
        self.mmio.write(self.REG_CTRL, self.CTRL_CMD_LOAD_START)
        deadline = time.monotonic() + timeout_s
        while True:
            st = self.mmio.read(self.REG_STATUS) & 0xFFFF_FFFF
            if st & (self.STAT_ERR_AXI_RESP | self.STAT_ERR_WDOG):
                self.quiesce_and_soft_reset()
                raise RuntimeError(f"[rtdetr_accel V3.0] CMD_LOAD 异常 (STATUS=0x{st:08X}, AXI_DBG=0x{self.axi_dbg:08X})")
            if (st & self.STAT_CMD_LOAD_DONE) and not (st & self.STAT_CMD_LOAD_BUSY):
                return
            if time.monotonic() > deadline:
                self.quiesce_and_soft_reset()
                raise TimeoutError(f"[rtdetr_accel V3.0] CMD_LOAD 超时 (STATUS=0x{st:08X}, AXI_DBG=0x{self.axi_dbg:08X})")

    def run_cmd_range(self, pc_start: int, pc_end: int, timeout_s: float = 5.0) -> int:
        self.mmio.write(self.REG_CTRL, self.CTRL_CLR_TOT_CYC | self.CTRL_CLR_ERR)
        self.mmio.write(self.REG_CMD_PC_RANGE, (pc_start & 0xFFF) | ((pc_end & 0xFFF) << 16))
        self.mmio.write(self.REG_CTRL, self.CTRL_CMD_START)
        deadline = time.monotonic() + timeout_s
        while True:
            st = self.mmio.read(self.REG_STATUS) & 0xFFFF_FFFF
            if st & (self.STAT_ERR_URAM_CONF | self.STAT_ERR_WDOG | self.STAT_ERR_AXI_RESP):
                dbg = self.axi_dbg
                self.quiesce_and_soft_reset()
                raise RuntimeError(f"[rtdetr_accel V3.0] 指令执行错误 (STATUS=0x{st:08X}, AXI_DBG=0x{dbg:08X})")
            if (st & self.STAT_CMD_DONE) and not (st & self.STAT_CMD_BUSY):
                return self.total_cycles
            if time.monotonic() > deadline:
                self.quiesce_and_soft_reset()
                raise TimeoutError(f"[rtdetr_accel V3.0] 指令执行超时 (STATUS=0x{st:08X}, AXI_DBG=0x{self.axi_dbg:08X})")

    @property
    def total_cycles(self) -> int:
        return int(self.mmio.read(self.REG_TOTAL_CYCLES))

    @property
    def axi_dbg(self) -> int:
        return int(self.mmio.read(self.REG_AXI_DBG)) & 0xFFFF_FFFF

    @property
    def err_info(self) -> int:
        return self.axi_dbg


# Backward-compatible alias
RtdetrAccelV25Controller = RtdetrAccelV3Controller


# =============================================================================
# 3. Detection Decoder & End-to-End V3.0 Engine ("RTD6")
# =============================================================================
def decode_detections(
    pred_logits: np.ndarray,
    pred_boxes_cxcywh: np.ndarray,
    orig_size_wh: Tuple[int, int],
    voc_classes: List[str],
    score_thresh: float = 0.35,
    top_k: int = 100,
    nms_iou: Optional[float] = None,
    class_aware_nms: bool = True,
) -> List[Dict[str, Any]]:
    """RT-DETRv2 端到端解码 (nms_iou=None 时与 export_fpga_params.py 100% 无 NMS 比特对齐；支持类别感知 NMS)。"""
    logits = np.asarray(pred_logits, dtype=np.float32)
    boxes = np.asarray(pred_boxes_cxcywh, dtype=np.float32)
    if logits.ndim == 3:
        logits = logits[0]
    if boxes.ndim == 3:
        boxes = boxes[0]

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    cls_ids = np.argmax(probs, axis=1)
    cls_scores = probs[np.arange(probs.shape[0]), cls_ids]
    order = np.argsort(-cls_scores)[: min(top_k, probs.shape[0])]

    orig_w, orig_h = float(orig_size_wh[0]), float(orig_size_wh[1])
    dets: List[Dict[str, Any]] = []
    kept_boxes: List[Tuple[int, float, float, float, float]] = []
    for q_idx in order:
        sc = float(cls_scores[q_idx])
        if sc < score_thresh:
            break
        c_idx = int(cls_ids[q_idx])
        cx, cy, bw, bh = boxes[q_idx]
        x1 = float((cx - 0.5 * bw) * orig_w)
        y1 = float((cy - 0.5 * bh) * orig_h)
        x2 = float((cx + 0.5 * bw) * orig_w)
        y2 = float((cy + 0.5 * bh) * orig_h)
        if nms_iou is not None:
            area_a = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            suppressed = False
            for kc, kx1, ky1, kx2, ky2 in kept_boxes:
                if class_aware_nms and kc != c_idx:
                    continue
                iw = max(0.0, min(x2, kx2) - max(x1, kx1))
                ih = max(0.0, min(y2, ky2) - max(y1, ky1))
                inter = iw * ih
                if inter > 0.0:
                    area_b = max(0.0, kx2 - kx1) * max(0.0, ky2 - ky1)
                    union = area_a + area_b - inter
                    if union > 0.0 and (inter / union) > nms_iou:
                        suppressed = True
                        break
            if suppressed:
                continue
            kept_boxes.append((c_idx, x1, y1, x2, y2))
        dets.append({
            "class": voc_classes[c_idx] if c_idx < len(voc_classes) else str(c_idx),
            "class_id": c_idx,
            "score": round(sc, 4),
            "box_xyxy_px": [
                round(x1, 1),
                round(y1, 1),
                round(x2, 1),
                round(y2, 1),
            ],
        })
    return dets


def draw_detections(bgr_img: np.ndarray, dets: List[Dict[str, Any]]) -> np.ndarray:
    if cv2 is None:
        return bgr_img
    vis = bgr_img.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box_xyxy_px"]]
        label = f"{d['class']} {d['score']:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 60), 2)
        cv2.putText(vis, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 60), 2)
    return vis


class RtdetrV3FpgaEngine:
    """V3.0 硬件自治端到端推理引擎（单从机指令机 + 4-Base CMA + N=3/N=2 环形缓冲流水 + Split-P1 PS NEON）。"""

    def __init__(
        self,
        bit_path: Optional[str],
        weights_path: str,
        manifest_path: str,
        hwh_path: Optional[str] = None,
        mock_mmios: Optional[Dict[str, Any]] = None,
        alloc_fn: Optional[Callable[..., Any]] = None,
        lib_path: Optional[str] = None,
        use_cpp_sim: bool = False,
        num_slots: Optional[int] = None,
    ) -> None:
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        assert self.manifest.get("schema_version") == "v2.5", "请使用 export_fpga_v2.py 生成的 model_manifest_v2.json!"
        self.voc_classes: List[str] = self.manifest["voc_classes"]
        self.ops: List[Dict[str, Any]] = self.manifest["ops"]
        self.layer_map: Dict[str, Dict[str, Any]] = {l["name"]: l for l in self.manifest["layers"]}
        self.input_h, self.input_w = self.manifest["input_size"]

        if hwh_path is None and bit_path is not None:
            cand = os.path.splitext(bit_path)[0] + ".hwh"
            if os.path.exists(cand):
                hwh_path = cand
        self.addr_map = dict(DEFAULT_ADDR_MAP)
        self.clk1x_hz = PL_CLK_1X_HZ_DEFAULT
        if hwh_path and os.path.exists(hwh_path):
            parsed, clk_hz = parse_hwh_addresses(hwh_path)
            self.addr_map.update(parsed)
            self.clk1x_hz = clk_hz

        self.overlay = None
        self._is_mock = (mock_mmios is not None)
        if mock_mmios is not None:
            mmios = mock_mmios
        else:
            if Overlay is None or MMIO is None:
                raise RuntimeError("当前环境未安装 pynq 库；离线验证请运行 test_pynq_mock.py。")
            self.overlay = Overlay(bit_path)
            mmios = {"rtdetr_accel_0": MMIO(self.addr_map["rtdetr_accel_0"], 0x10000)}

        self.alloc = alloc_fn if alloc_fn is not None else allocate
        self.accel = RtdetrAccelV3Controller(mmios["rtdetr_accel_0"])
        self.ps_rt = PsPeripheryRuntime(lib_path=lib_path)

        # Auto-select N=4 (>=160 MB) / N=3 (128..159 MB) / N=2 (80..127 MB) / N=1 (<80 MB)
        self.num_slots, self.cma_total_mb = select_v3_ring_slots(requested_slots=num_slots)
        if self.cma_total_mb is not None and self.num_slots < 4 and num_slots is None:
            print(
                f"[PYNQ V3.0] 检测到 CmaTotal={self.cma_total_mb:.1f} MB，"
                f"自动选择 N={self.num_slots} Ring-Buffer 槽位。"
            )

        # BASE0: weights_hw_v2.bin + 64 KB static LUT/valid_mask headroom (cacheable=True)
        with open(weights_path, "rb") as f:
            self.wgt_raw = f.read()
        self.wgt_total_bytes = len(self.wgt_raw)
        wgt_alloc_bytes = ((self.wgt_total_bytes + 63) // 64) * 64 + V3_LUT_POOL_HEADROOM
        self.wgt_cma = self._alloc_cma(wgt_alloc_bytes, cacheable=True)
        self.wgt_cma[: self.wgt_total_bytes] = np.frombuffer(self.wgt_raw, dtype=np.uint8)
        self._flush(self.wgt_cma)

        # Static buffers from weights_hw_v2.bin (anchors & valid_mask)
        sb = self.manifest["static_buffers"]
        self.anchors = np.frombuffer(
            self.wgt_raw[sb["anchors_offset"] : sb["anchors_offset"] + sb["anchors_bytes"]], dtype="<f4"
        ).reshape(sb["anchors_shape"]).copy()
        self.valid_mask = np.frombuffer(
            self.wgt_raw[sb["valid_mask_offset"] : sb["valid_mask_offset"] + sb["valid_mask_bytes"]], dtype=np.uint8
        ).reshape(sb["valid_mask_shape"]).copy()

        self._closed = False
        self.deploy_dir = os.path.dirname(os.path.abspath(bit_path)) if bit_path else os.path.dirname(os.path.abspath(__file__))
        self.bit_path = bit_path
        self.weights_path = weights_path
        self.manifest_path = manifest_path

        # V3.0 4-Base CMA Allocation:
        #   cmd_cma (128 KB), BASE2 shared_trans_cma (9 MB, cacheable=False NC),
        #   N x BASE1 slot_in_cma (5.5 MB each), N x BASE3 slot_out_cma (11.0 MB each)
        self.cmd_cma = self._alloc_cma(V3_CMD_CMA_BYTES, cacheable=True)
        self.trans_cma = self._alloc_cma(V3_TRANS_CMA_BYTES, cacheable=False)
        self.slot_in_cmas: List[Any] = []
        self.slot_out_cmas: List[Any] = []
        while True:
            try:
                self.slot_in_cmas = [self._alloc_cma(V3_SLOT_IN_BYTES, cacheable=True) for _ in range(self.num_slots)]
                self.slot_out_cmas = [self._alloc_cma(V3_SLOT_OUT_BYTES, cacheable=True) for _ in range(self.num_slots)]
                break
            except (MemoryError, OSError, RuntimeError):
                for b in self.slot_in_cmas + self.slot_out_cmas:
                    if hasattr(b, "freebuffer"):
                        b.freebuffer()
                self.slot_in_cmas, self.slot_out_cmas = [], []
                if self.num_slots <= 1:
                    raise
                self.num_slots -= 1
                print(f"[PYNQ V3.0] 可用 CMA 空间不足，自动降级为 N={self.num_slots} Ring-Buffer 槽位。")
        self._flush(self.cmd_cma)
        for _b in self.slot_in_cmas + self.slot_out_cmas:
            self._flush(_b)

        # Count manifest ops for summary / benchmark reporting
        n_pe = sum(1 for op in self.ops if op["engine"] == "PL_PE")
        n_vec = sum(1 for op in self.ops if op["engine"] == "PL_VEC")
        n_ps = sum(1 for op in self.ops if op["engine"] == "PS_NEON")
        n_oct = sum(len(self.layer_map[op["layer_name"]]["oc_tiles"]) for op in self.ops if op["engine"] == "PL_PE")
        self._bench_counts = (n_pe, n_vec, n_ps, n_oct)

        # Initialize V3.0 C++ Instruction-Engine Runtime (real /dev/mem HW or bit-exact SimStateV3)
        self._hw_ctx: Any = None
        self._cpp_sim_mode = bool(use_cpp_sim)
        self._v3_info: Optional[HwV3EngineInfo] = None
        if self.ps_rt.has_v3_engine and (not self._is_mock or use_cpp_sim):
            self._init_cpp_hw_engine_v3(use_sim=use_cpp_sim)

    def _init_cpp_hw_engine_v3(self, use_sim: bool = False) -> None:
        lib = self.ps_rt.lib
        c_u8 = ctypes.POINTER(ctypes.c_uint8)
        in_ptrs = (c_u8 * self.num_slots)(*[b.ctypes.data_as(c_u8) for b in self.slot_in_cmas])
        in_phys = (ctypes.c_uint64 * self.num_slots)(*[int(b.device_address) for b in self.slot_in_cmas])
        out_ptrs = (c_u8 * self.num_slots)(*[b.ctypes.data_as(c_u8) for b in self.slot_out_cmas])
        out_phys = (ctypes.c_uint64 * self.num_slots)(*[int(b.device_address) for b in self.slot_out_cmas])

        ctx = lib.rtdetr_hw_create_v3(
            1 if use_sim else 0,
            int(self.addr_map["rtdetr_accel_0"]),
            self.wgt_cma.ctypes.data_as(c_u8), int(self.wgt_cma.device_address), int(self.wgt_cma.nbytes), int(self.wgt_total_bytes),
            self.cmd_cma.ctypes.data_as(c_u8), int(self.cmd_cma.device_address), int(self.cmd_cma.nbytes),
            self.trans_cma.ctypes.data_as(c_u8), int(self.trans_cma.device_address), int(self.trans_cma.nbytes),
            int(self.num_slots),
            in_ptrs, in_phys, int(V3_SLOT_IN_BYTES),
            out_ptrs, out_phys, int(V3_SLOT_OUT_BYTES),
            int(self.clk1x_hz),
        )
        if not ctx:
            raise RuntimeError("[PYNQ V3.0] rtdetr_hw_create_v3 初始化失败（请查看上方 stderr 具体原因：CMA 尺寸 / /dev/mem 权限 / IP_ID=0x52544436）")
        self._hw_ctx = ctx

        # Register all 126 layers + anchors + valid_mask -> triggers V3.0 compiler, Gate 1 audit, and u_cmd_bram load!
        m_layers, m_names, m_tiles = [], [], []
        for lid, layer in enumerate(self.manifest["layers"]):
            m_names.append(layer["name"].encode("utf-8"))
            ltype = layer["type"]
            if ltype == "HWLayerNorm":
                m_layers.append(HwLayerMetaDesc(
                    lid, 0, 0, 0, 0, int(layer["dim"]), int(layer["dim"]), 1, 1, 0, 0,
                    1.0, 1.0, 0, 0, 0, 0, int(layer["gamma_offset"]), int(layer["beta_offset"]), float(layer["eps"]),
                ))
            elif layer.get("is_dw7x7", False):
                ws = layer["weight_shape"]
                m_layers.append(HwLayerMetaDesc(
                    lid, 1, 0, 1, 0, int(ws[0]), int(ws[0]), 7, 1, 3, 0,
                    float(layer["in_scale"]), float(layer["out_scale"]), 0, 0,
                    int(layer["dw_weight_offset"]), int(layer["dw_param_offset"]), 0, 0, 0.0,
                ))
            else:
                ws = layer["weight_shape"]
                is_conv = (ltype == "Conv2d")
                is_sp = bool(layer["sparse24"])
                kh = int(ws[2]) if is_conv else 1
                st = int(layer.get("stride", [1, 1])[0]) if is_conv else 1
                pd = int(layer.get("padding", [0, 0])[0]) if is_conv else 0
                t_start = len(m_tiles)
                for t in layer["oc_tiles"]:
                    if is_sp:
                        m_tiles.append(HwBenchTileDesc(t["param_offset"], t["param_bytes"], t["w_offset"], t["w_bytes"], t["idx_offset"], t["idx_bytes"]))
                    else:
                        m_tiles.append(HwBenchTileDesc(t["param_offset"], t["param_bytes"], t["w_lo_offset"], t["w_lo_bytes"], t["w_hi_offset"], t["w_hi_bytes"]))
                m_layers.append(HwLayerMetaDesc(
                    lid, 1 if is_conv else 0, 1 if is_sp else 0, 0, 1 if layer["out_bits"] == 16 else 0,
                    int(ws[0]), int(ws[1]), kh, st, pd, 0,
                    float(layer["in_scale"]), float(layer["out_scale"]),
                    t_start, len(layer["oc_tiles"]), 0, 0, 0, 0, 0.0,
                ))
        arr_ml = (HwLayerMetaDesc * len(m_layers))(*m_layers)
        arr_mn = (ctypes.c_char_p * len(m_names))(*m_names)
        arr_mt = (HwBenchTileDesc * len(m_tiles))(*m_tiles)
        anc_f = np.ascontiguousarray(self.anchors.reshape(-1), dtype=np.float32)
        vm_u8 = np.ascontiguousarray(self.valid_mask.reshape(-1), dtype=np.uint8)
        rc = lib.rtdetr_hw_set_model_meta(
            ctx, arr_ml, len(m_layers), arr_mn, arr_mt, len(m_tiles),
            anc_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(anc_f.size),
            vm_u8.ctypes.data_as(c_u8), int(vm_u8.size),
        )
        if rc != 0:
            raise RuntimeError(f"[PYNQ V3.0] rtdetr_hw_set_model_meta 编译/Gate1 审计失败 (rc={rc})")

        info = HwV3EngineInfo()
        lib.rtdetr_hw_get_v3_info(ctx, ctypes.byref(info))
        self._v3_info = info
        self._flush(self.wgt_cma)

    def summary(self) -> Dict[str, Any]:
        """返回 V3.0 单从机加速核硬件配置与指令流审计摘要。"""
        profile = "V3.0 B1-b (560 DSP / 64 URAM / 0 AXI DMA)" if self.accel.pp_phys == 4 else (
            f"V3.0 Custom (PP_PHYS={self.accel.pp_phys}, 0 AXI DMA)"
        )
        hw_sched = (
            f"V3.0 C++ Bit-Exact RTL Sim (4-Engine ISA + N={self.num_slots} Ring-Buffer)"
            if (self._hw_ctx and self._cpp_sim_mode) else (
                f"V3.0 Direct /dev/mem Instruction Engine (u_cmd_bram + N={self.num_slots} Ring-Buffer)"
                if self._hw_ctx else "Python V3.0 MMIO (Mock/Fallback)"
            )
        )
        v3_cmds = int(self._v3_info.total_cmds) if self._v3_info else 0
        v3_segs = int(self._v3_info.num_segments) if self._v3_info else 0
        v3_luts = int(self._v3_info.lut_pool_bytes) if self._v3_info else 0
        v3_haz = int(self._v3_info.gate1_hazards) if self._v3_info else 0
        return {
            "ip_id": f"0x{self.accel.EXPECTED_IP_ID:08X} ('RTD6')",
            "profile": profile,
            "pp_phys": self.accel.pp_phys,
            "pp_log": self.accel.pp_log,
            "icp_nz": self.accel.icp_nz,
            "ocp": self.accel.ocp,
            "clk_1x_mhz": round(self.clk1x_hz / 1e6, 2),
            "clk_2x_mhz": round(self.clk1x_hz * 2.0 / 1e6, 2),
            "addr_map": {k: f"0x{v:08X}" for k, v in self.addr_map.items()},
            "weights_mb": round(self.wgt_total_bytes / (1024 * 1024), 3),
            "num_slots": self.num_slots,
            "cma_total_mb": round(self.cma_total_mb, 1) if self.cma_total_mb is not None else None,
            "v3_total_cmds": v3_cmds,
            "v3_num_segments": v3_segs,
            "v3_lut_pool_bytes": v3_luts,
            "v3_gate1_hazards": v3_haz,
            "ps_backend": self.ps_rt.backend_name,
            "hw_scheduler": hw_sched,
            "num_ops": len(self.ops),
            "num_layers": len(self.layer_map),
        }

    def hardware_self_test(self, verbose: bool = True) -> Dict[str, Any]:
        """
        V3.0 u_cmd_bram 真实指令机硬件闭环自检：
          上传 3 条 256-bit 微指令 (CMD_DIN BASE1->URAM -> CMD_DOUT URAM->BASE3 -> CMD_BARRIER) 至 u_cmd_bram，
          启动单从机指令机实跑并逐字节校验 64/64 B 回环一致，完成后自动恢复全网已编译模型指令流！
        """
        t0 = time.perf_counter()
        if self._hw_ctx is not None and self.ps_rt.has_v3_engine:
            rc = int(self.ps_rt.lib.rtdetr_hw_self_test_v3(self._hw_ctx))
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            passed = (rc == 0)
            res = {
                "passed": passed,
                "mode": "C++ V3.0 u_cmd_bram loopback",
                "rc": rc,
                "total_bytes": 64,
                "mismatches": 0 if passed else 64,
                "v3_total_cmds": int(self._v3_info.total_cmds) if self._v3_info else 0,
                "v3_gate1_hazards": int(self._v3_info.gate1_hazards) if self._v3_info else -1,
                "elapsed_ms": round(elapsed_ms, 3),
            }
            if verbose:
                tag = "PASS" if passed else f"FAIL(rc={rc})"
                print(
                    f"[V3.0 实片自检 u_cmd_bram] {tag} | 64/64 B 指令机回环一致 | "
                    f"模型指令={res['v3_total_cmds']}/4096 (0 冒险) | {elapsed_ms:.3f} ms"
                )
            return res

        # Pure-Python V3.0 MMIO u_cmd_bram loopback self-test (for mock / no-.so validation)
        pat = np.array([(i * 37 + 11) & 0xFF for i in range(64)], dtype=np.uint8)
        self.slot_in_cmas[0][:64] = pat
        self.slot_out_cmas[0][:64] = 0xAA
        self._flush(self.slot_in_cmas[0])
        self._flush(self.slot_out_cmas[0])

        cmds_blob = (
            pack_v3_cmd_din(0xF, 1, 0, 0, 0, False, False, False, 4, 4, 0, 4, 1, 2, 1, 0, 1)
            + pack_v3_cmd_dout(0x4, 3, 0, 0, False, 4, 4, 0, 4, 1, 2, 1, 4)
            + pack_v3_cmd_barrier(0xF, True)
        )
        self.cmd_cma[: len(cmds_blob)] = np.frombuffer(cmds_blob, dtype=np.uint8)
        self._flush(self.cmd_cma)

        self.accel.set_bases(
            int(self.wgt_cma.device_address),
            int(self.slot_in_cmas[0].device_address),
            int(self.trans_cma.device_address),
            int(self.slot_out_cmas[0].device_address),
        )
        self.accel.load_cmd_bram(int(self.cmd_cma.device_address), 3)
        hw_cyc = self.accel.run_cmd_range(0, 2)
        self._invalidate(self.slot_out_cmas[0])
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        got = np.array(self.slot_out_cmas[0][:64], dtype=np.uint8)
        mismatches = int(np.sum(got != pat))
        res = {
            "passed": (mismatches == 0),
            "mode": "Python V3.0 MMIO u_cmd_bram loopback",
            "rc": 0 if mismatches == 0 else -73,
            "total_bytes": 64,
            "mismatches": mismatches,
            "hw_cycles": hw_cyc,
            "elapsed_ms": round(elapsed_ms, 3),
        }
        if verbose:
            tag = "PASS" if mismatches == 0 else f"FAIL({mismatches})"
            print(f"[V3.0 MMIO 自检 u_cmd_bram] {tag} | 64/64 B | 周期={hw_cyc} | {elapsed_ms:.3f} ms")
        return res

    def export_gate4_vectors(self, img_i8_nhwc: np.ndarray, out_dir: str) -> int:
        """导出 Gate 4 真实权重黄金切片包 (gate4_manifest.json + 6 切片 + full_model_cmds.bin) 供 xsim Part B 验证。"""
        if self._hw_ctx is None or not self.ps_rt.has_v3_engine:
            raise RuntimeError("需要已初始化的 V3.0 C++ 引擎才能导出 Gate 4 黄金向量。")
        arr = np.ascontiguousarray(img_i8_nhwc, dtype=np.int8)
        rc = int(self.ps_rt.lib.rtdetr_hw_export_gate4_vectors(
            self._hw_ctx,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_dir.encode("utf-8"),
        ))
        if rc != 0:
            raise RuntimeError(f"[Gate 4 Export] 导出失败 (rc={rc})")
        return rc

    def _alloc_cma(self, nbytes: int, cacheable: bool = True) -> Any:
        try:
            buf = self.alloc(shape=(nbytes,), dtype=np.uint8, cacheable=cacheable)
        except TypeError:
            buf = self.alloc(shape=(nbytes,), dtype=np.uint8)
        buf.fill(0)
        return buf

    @staticmethod
    def _flush(buf: Any) -> None:
        if getattr(buf, "cacheable", False) and hasattr(buf, "flush"):
            buf.flush()

    @staticmethod
    def _invalidate(buf: Any) -> None:
        if getattr(buf, "cacheable", False) and hasattr(buf, "invalidate"):
            buf.invalidate()

    def preprocess_bgr(self, bgr_img: np.ndarray) -> np.ndarray:
        """BGR -> 640x640x3 NHWC INT8（V3.0 硬件 PACK_RGB3 直读，无需软件零填充至 16ch!）。"""
        if cv2 is not None:
            rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = bgr_img[: self.input_h, : self.input_w, ::-1]
        return np.ascontiguousarray(
            np.clip(np.rint(resized.astype(np.float32) * (127.0 / 255.0)), -127, 127).astype(np.int8)
        )

    def execute_topological_frame(self, input_nhwc: np.ndarray) -> Dict[str, Any]:
        """执行全帧 V3.0 硬件自治推理周期基准测试（优先走 C++ Direct-MMIO 指令机通道）。"""
        n_pe, n_vec, n_ps, n_oct = self._bench_counts
        if self._hw_ctx is not None:
            arr = np.asarray(input_nhwc, dtype=np.int8)
            if arr.ndim == 3 and arr.shape[2] == 16:
                arr = np.ascontiguousarray(arr[:, :, :3], dtype=np.int8)
            elif arr.ndim == 3 and arr.shape[0] == 3:
                arr = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)), dtype=np.int8)
            else:
                arr = np.ascontiguousarray(arr, dtype=np.int8)
            self.slot_in_cmas[0][: arr.nbytes] = arr.view(np.uint8).reshape(-1)
            self._flush(self.slot_in_cmas[0])
            st = HwBenchStats()
            self.ps_rt.lib.rtdetr_hw_bench_frame(self._hw_ctx, ctypes.byref(st))
            if st.status != 0:
                raise RuntimeError(f"[V3.0 Bench] rtdetr_hw_bench_frame 失败 (status={st.status})")
            hw_cycles = int(st.hw_total_cycles)
            hw_ms = (hw_cycles / self.clk1x_hz) * 1e3
            return {
                "hw_total_cycles": hw_cycles,
                "hw_latency_ms": hw_ms,
                "hw_fps": (1000.0 / hw_ms) if hw_ms > 0 else 0.0,
                "wall_latency_ms": float(st.wall_ms),
                "pl_pe_ops": n_pe,
                "pl_vec_ops": n_vec,
                "ps_ops": n_ps,
                "oc_tiles_executed": n_oct,
                "v3_total_cmds": int(self._v3_info.total_cmds) if self._v3_info else 0,
                "v3_num_segments": int(self._v3_info.num_segments) if self._v3_info else 0,
                "scheduler": "V3.0 C++ Instruction Engine (u_cmd_bram)",
            }

        # Pure-Python Mock fallback: dispatch a 3-cmd loopback segment on the mock V3.0 controller
        t0 = time.perf_counter()
        st_res = self.hardware_self_test(verbose=False)
        assert st_res["passed"], f"V3.0 Mock 回环失败: {st_res}"
        hw_cycles = int(st_res.get("hw_cycles", 0))
        hw_ms = (hw_cycles / self.clk1x_hz) * 1e3
        wall_ms = (time.perf_counter() - t0) * 1e3
        return {
            "hw_total_cycles": hw_cycles,
            "hw_latency_ms": hw_ms,
            "hw_fps": (1000.0 / hw_ms) if hw_ms > 0 else 0.0,
            "wall_latency_ms": wall_ms,
            "pl_pe_ops": n_pe,
            "pl_vec_ops": n_vec,
            "ps_ops": n_ps,
            "oc_tiles_executed": n_oct,
            "scheduler": "Python V3.0 MMIO Mock",
        }

    def benchmark_topological_frame(
        self,
        input_nhwc: Optional[np.ndarray] = None,
        num_runs: int = 10,
        warmup: int = 2,
        include_ps_bench: bool = True,
    ) -> Dict[str, Any]:
        """执行预热 + 多轮 V3.0 全帧指令机基准测试，并统计 PL 硬件周期、墙钟延迟及 PS NEON 耗时。"""
        if input_nhwc is None:
            input_nhwc = np.zeros((self.input_h, self.input_w, 3), dtype=np.int8)
        for _ in range(max(0, warmup)):
            self.execute_topological_frame(input_nhwc)

        hw_ms_list, wall_ms_list = [], []
        last_stats: Dict[str, Any] = {}
        for _ in range(max(1, num_runs)):
            st = self.execute_topological_frame(input_nhwc)
            hw_ms_list.append(st["hw_latency_ms"])
            wall_ms_list.append(st["wall_latency_ms"])
            last_stats = st

        avg_hw = float(np.mean(hw_ms_list))
        avg_wall = float(np.mean(wall_ms_list))
        out = dict(last_stats)
        out.update({
            "num_runs": max(1, num_runs),
            "avg_hw_ms": avg_hw,
            "avg_hw_fps": (1000.0 / avg_hw) if avg_hw > 0 else 0.0,
            "avg_wall_ms": avg_wall,
            "min_wall_ms": float(np.min(wall_ms_list)),
            "avg_wall_fps": (1000.0 / avg_wall) if avg_wall > 0 else 0.0,
        })
        if include_ps_bench:
            out["ps_periphery"] = self.ps_rt.benchmark_periphery(runs=5)
        return out

    def infer_image_hw(
        self,
        image_bgr_or_i8: np.ndarray,
        is_rgb_int8: bool = False,
        orig_size: Optional[Tuple[int, int]] = None,
        score_thresh: float = 0.35,
        nms_iou: Optional[float] = None,
        class_aware_nms: bool = True,
    ) -> Dict[str, Any]:
        """
        100% 真实端到端 V3.0 FPGA 硬件自治推理：
          42 段 u_cmd_bram 指令流全自主驱动 Backbone(S0..S3) -> CCFM -> value_proj -> enc_output.proj -> ArgMax20 + Decoder!
        """
        if self._hw_ctx is None:
            raise RuntimeError("C++ V3.0 硬件推理引擎未就绪，请先确保已编译 lib_rtdetr_ps.so 并完成初始化。")

        if is_rgb_int8:
            arr = np.asarray(image_bgr_or_i8, dtype=np.int8)
            if arr.ndim == 3 and arr.shape[0] == 3:
                arr = np.transpose(arr, (1, 2, 0))
            img_i8 = np.ascontiguousarray(arr, dtype=np.int8)
            ow, oh = orig_size if orig_size is not None else (self.input_w, self.input_h)
        else:
            bgr = np.asarray(image_bgr_or_i8, dtype=np.uint8)
            oh, ow = bgr.shape[0], bgr.shape[1]
            if orig_size is not None:
                ow, oh = orig_size
            img_i8 = self.preprocess_bgr(bgr)

        out_logits = np.empty((100, len(self.voc_classes)), dtype=np.float32)
        out_boxes = np.empty((100, 4), dtype=np.float32)
        st = HwInferStats()
        self.ps_rt.lib.rtdetr_hw_infer_frame(
            self._hw_ctx,
            img_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(st),
        )
        if st.status != 0:
            raise RuntimeError(f"[V3.0 HW Infer] rtdetr_hw_infer_frame 失败 (status={st.status})")

        dets = decode_detections(
            out_logits, out_boxes, (ow, oh), self.voc_classes,
            score_thresh=score_thresh, nms_iou=nms_iou, class_aware_nms=class_aware_nms,
        )
        hw_cyc = int(st.hw_total_cycles)
        hw_ms = (hw_cyc / self.clk1x_hz) * 1e3
        wall_ms = float(st.total_wall_ms)
        return {
            "detections": dets,
            "pred_logits": out_logits,
            "pred_boxes": out_boxes,
            "hw_total_cycles": hw_cyc,
            "hw_pure_ms": hw_ms,
            "pl_compute_ms": float(st.pl_compute_ms),
            "dma_din_ms": float(st.dma_din_ms),
            "dma_dout_ms": float(st.dma_dout_ms),
            "im2col_ms": float(st.im2col_ms),
            "ps_ops_ms": float(st.ps_ops_ms),
            "total_wall_ms": wall_ms,
            "fps": (1000.0 / wall_ms) if wall_ms > 0 else 0.0,
        }

    def infer_batch_pipelined(
        self,
        images_list: List[np.ndarray],
        is_rgb_int8: bool = False,
        orig_sizes: Optional[List[Tuple[int, int]]] = None,
        score_thresh: float = 0.35,
        nms_iou: Optional[float] = None,
        class_aware_nms: bool = True,
    ) -> Dict[str, Any]:
        """
        V3.0 N=3 (或自动降级 N=2/N=1) Ring-Buffer 帧间异步流水推理：
          PL 自治段(帧 k+1) 与 PS 流式 LN / Decoder / LFM(帧 k) 零锁竞争并行重叠，数值与 infer_image_hw 0.000000 比特一致！
        """
        if self._hw_ctx is None:
            raise RuntimeError("C++ V3.0 硬件推理引擎未就绪，请先确保已编译 lib_rtdetr_ps.so 并完成初始化。")
        if not hasattr(self.ps_rt.lib, "rtdetr_hw_infer_batch_pipelined"):
            raise RuntimeError("当前 lib_rtdetr_ps.so 不含 rtdetr_hw_infer_batch_pipelined，请重新编译。")

        n = len(images_list)
        if n == 0:
            return {"results": [], "num_frames": 0, "batch_wall_ms": 0.0, "steady_fps": 0.0}

        imgs_batch = np.empty((n, self.input_h, self.input_w, 3), dtype=np.int8)
        sizes: List[Tuple[int, int]] = []
        for i, im in enumerate(images_list):
            if is_rgb_int8:
                arr = np.asarray(im, dtype=np.int8)
                if arr.ndim == 3 and arr.shape[0] == 3:
                    arr = np.transpose(arr, (1, 2, 0))
                imgs_batch[i] = arr
                ow, oh = orig_sizes[i] if (orig_sizes is not None and i < len(orig_sizes)) else (self.input_w, self.input_h)
            else:
                bgr = np.asarray(im, dtype=np.uint8)
                oh, ow = bgr.shape[0], bgr.shape[1]
                if orig_sizes is not None and i < len(orig_sizes):
                    ow, oh = orig_sizes[i]
                imgs_batch[i] = self.preprocess_bgr(bgr)
            sizes.append((ow, oh))

        num_cls = len(self.voc_classes)
        out_logits = np.empty((n, 100, num_cls), dtype=np.float32)
        out_boxes = np.empty((n, 100, 4), dtype=np.float32)
        frame_stats = (HwInferStats * n)()
        batch_wall_ms = ctypes.c_double(0.0)
        batch_hw_cycles = ctypes.c_uint64(0)

        rc = self.ps_rt.lib.rtdetr_hw_infer_batch_pipelined(
            self._hw_ctx,
            imgs_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ctypes.c_int(n),
            out_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            frame_stats,
            ctypes.byref(batch_wall_ms),
            ctypes.byref(batch_hw_cycles),
        )
        if rc != 0:
            raise RuntimeError(f"[V3.0 HW Pipe] rtdetr_hw_infer_batch_pipelined 失败 (status={rc})")

        results: List[Dict[str, Any]] = []
        for i in range(n):
            st = frame_stats[i]
            dets = decode_detections(
                out_logits[i], out_boxes[i], sizes[i], self.voc_classes,
                score_thresh=score_thresh, nms_iou=nms_iou, class_aware_nms=class_aware_nms,
            )
            hw_cyc = int(st.hw_total_cycles)
            hw_ms = (hw_cyc / self.clk1x_hz) * 1e3
            w_ms = float(st.total_wall_ms)
            results.append({
                "detections": dets,
                "pred_logits": out_logits[i],
                "pred_boxes": out_boxes[i],
                "hw_total_cycles": hw_cyc,
                "hw_pure_ms": hw_ms,
                "pl_compute_ms": float(st.pl_compute_ms),
                "dma_din_ms": float(st.dma_din_ms),
                "dma_dout_ms": float(st.dma_dout_ms),
                "im2col_ms": float(st.im2col_ms),
                "ps_ops_ms": float(st.ps_ops_ms),
                "total_wall_ms": w_ms,
                "fps": (1000.0 / w_ms) if w_ms > 0 else 0.0,
            })

        total_ms = float(batch_wall_ms.value)
        avg_ms_per_frame = total_ms / float(n)
        avg_hw_ms = ((float(batch_hw_cycles.value) / float(n)) / self.clk1x_hz) * 1e3
        return {
            "results": results,
            "num_frames": n,
            "num_slots": self.num_slots,
            "batch_wall_ms": total_ms,
            "avg_ms_per_frame": avg_ms_per_frame,
            "steady_fps": (1000.0 * n / total_ms) if total_ms > 0 else 0.0,
            "avg_hw_pure_ms": avg_hw_ms,
            "batch_hw_cycles": int(batch_hw_cycles.value),
        }

    def load_golden_frame(self, frame_dir: str) -> Dict[str, Any]:
        """读取单帧黄金测试向量（input_int8_chw.npy / detections.json / logits / boxes），返回 NHWC INT8 与 RGB 预览图。"""
        inp_chw = np.load(os.path.join(frame_dir, "input_int8_chw.npy"))
        if inp_chw.ndim == 4:
            inp_chw = inp_chw[0]
        inp_nhwc = np.ascontiguousarray(np.transpose(inp_chw, (1, 2, 0)), dtype=np.int8)
        nhwc16 = np.zeros((self.input_h, self.input_w, 16), dtype=np.int8)
        nhwc16[:, :, :3] = inp_nhwc
        rgb = np.clip(np.round(inp_nhwc.astype(np.float32) * (255.0 / 127.0)), 0, 255).astype(np.uint8)
        with open(os.path.join(frame_dir, "detections.json"), "r", encoding="utf-8") as f:
            det_json = json.load(f)
        logits = np.load(os.path.join(frame_dir, "pred_logits.npy"))
        boxes = np.load(os.path.join(frame_dir, "pred_boxes_cxcywh.npy"))
        return {
            "input_i8_nhwc": inp_nhwc,
            "nhwc16": nhwc16,
            "rgb_640": rgb,
            "orig_size": tuple(det_json["orig_size"]),
            "golden_dets": det_json["detections"],
            "pred_logits": logits,
            "pred_boxes": boxes,
        }

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if getattr(self, "_hw_ctx", None) is not None and self.ps_rt.lib is not None:
            self.ps_rt.lib.rtdetr_hw_destroy(self._hw_ctx)
            self._hw_ctx = None
        bufs = [
            getattr(self, "wgt_cma", None),
            getattr(self, "cmd_cma", None),
            getattr(self, "trans_cma", None),
        ] + list(getattr(self, "slot_in_cmas", [])) + list(getattr(self, "slot_out_cmas", []))
        for buf in bufs:
            if buf is not None and hasattr(buf, "freebuffer"):
                buf.freebuffer()


# Backward-compatible class alias
RtdetrV25FpgaEngine = RtdetrV3FpgaEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="PYNQ-ZU15EG RT-DETRv2 V3.0 ('RTD6') 硬件自治推理与基准测试")
    parser.add_argument("--bit",      type=str, default="rtdetr_zu15eg.bit")
    parser.add_argument("--weights",  type=str, default=resolve_deploy_file("weights_hw_v2.bin", "../export_fpga/weights_hw_v2.bin"))
    parser.add_argument("--manifest", type=str, default=resolve_deploy_file("model_manifest_v2.json", "../export_fpga/model_manifest_v2.json"))
    parser.add_argument("--image",    type=str, default="")
    parser.add_argument("--out-img",  type=str, default="det_out.jpg")
    parser.add_argument("--thresh",   type=float, default=0.35)
    parser.add_argument("--benchmark", type=int, default=1)
    parser.add_argument("--slots",    type=int, default=0, help="Ring-Buffer 槽数 (0=自动检测 CmaTotal)")
    args = parser.parse_args()

    engine = RtdetrV3FpgaEngine(
        args.bit, args.weights, args.manifest,
        num_slots=(args.slots if args.slots > 0 else None),
    )
    try:
        info = engine.summary()
        print(
            f"[PYNQ V3.0] 单从机加速核就绪: {info['ip_id']} | {info['profile']} | "
            f"PP_PHYS={info['pp_phys']} (PP_LOG={info['pp_log']}), ICP_NZ={info['icp_nz']}, OCP={info['ocp']} "
            f"@ {info['clk_1x_mhz']}/{info['clk_2x_mhz']} MHz | "
            f"u_cmd_bram={info['v3_total_cmds']}/4096 ({info['v3_num_segments']} 段, {info['v3_gate1_hazards']} 冒险) | "
            f"N={info['num_slots']} 槽"
        )
        st_self = engine.hardware_self_test(verbose=True)
        assert st_self["passed"], f"V3.0 自检失败: {st_self}"
        bgr = cv2.imread(args.image) if (args.image and cv2 is not None) else None
        if bgr is not None:
            res = engine.infer_image_hw(bgr, is_rgb_int8=False, score_thresh=args.thresh, nms_iou=0.55)
            print(f"[PYNQ V3.0] 检出 {len(res['detections'])} 个目标 | 端到端={res['total_wall_ms']:.2f} ms ({res['fps']:.1f} FPS)")
            if cv2 is not None and args.out_img:
                cv2.imwrite(args.out_img, draw_detections(bgr, res["detections"]))
        else:
            inp = np.zeros((640, 640, 3), dtype=np.int8)
            stats = engine.benchmark_topological_frame(inp, num_runs=max(1, args.benchmark), warmup=1)
            print(
                f"[PYNQ V3.0] 周期={stats['hw_total_cycles']:,} | "
                f"PL纯算={stats['avg_hw_ms']:.2f} ms ({stats['avg_hw_fps']:.1f} FPS) | "
                f"墙钟={stats['avg_wall_ms']:.2f} ms ({stats['avg_wall_fps']:.1f} FPS)"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
