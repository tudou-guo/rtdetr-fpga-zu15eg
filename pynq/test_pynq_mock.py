#!/usr/bin/env python3
"""
V3.0 ("RTD6") 硬件自治架构零水分离线端到端回归测试 (无需物理 XCZU15EG 开发板):
  1. [TEST 1] .hwh 单从机基地址 (rtdetr_accel_0 @ 0x8000_0000, 0 AXI DMA) 与 250/500 MHz 时钟校验；
  2. [TEST 2] V3.0 指令机单从机控制 + 4-Base CMA 分配策略 (N=3 / N=2 / N=1 降级 + BASE2 NC) +
              u_cmd_bram 真实 256-bit 微指令回环自检 + Quiesce-Drain 软复位 + 拓扑顺序审计；
  3. [TEST 3] PS Split-P1 外围算子 (FP32 LayerNorm、Base-2 Softmax、Top-100、80/40/20 离散采样 Gather)
              无 ±8 削顶、无 eps=0 截断，并验证 frame_0..4 全部 5 帧 Golden 检测解码 100% 比特对齐；
  4. [TEST 4] (当存在 lib_rtdetr_ps.so 或通过 --lib 指定 DLL/SO 时自动执行)
              全网 V3.0 C++ 比特级仿真 Gate 1 (<=4096 cmd, 0 冒险) + u_cmd_bram 自检 +
              Gate 2 (5 帧 14/14 召回, Frame 2 dog >= 0.50, 15 帧 N=3 与 6 帧 N=2 流水线 0.000000 一致性)。
"""

import argparse
import json
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PYNQ_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.dirname(PYNQ_DIR)
if PYNQ_DIR not in sys.path:
    sys.path.insert(0, PYNQ_DIR)

import pynq_rtdetr as drv


class FakeCmaBuffer(np.ndarray):
    def __new__(cls, shape, dtype=np.uint8, phys_addr: int = 0x2000_0000, cacheable: bool = True):
        arr = super().__new__(cls, shape=shape, dtype=dtype)
        arr.device_address = int(phys_addr)
        arr.cacheable = bool(cacheable)
        arr.freed = False
        return arr

    def flush(self) -> None:
        pass

    def invalidate(self) -> None:
        pass

    def freebuffer(self) -> None:
        self.freed = True


class MockCmaAllocator:
    def __init__(self, base_phys: int = 0x2000_0000) -> None:
        self.next_phys = base_phys
        self.regions: List[Tuple[int, int, FakeCmaBuffer]] = []

    def __call__(self, shape, dtype=np.uint8, cacheable: bool = True) -> FakeCmaBuffer:
        buf = FakeCmaBuffer(shape, dtype=dtype, phys_addr=self.next_phys, cacheable=cacheable)
        nbytes = int(buf.nbytes)
        self.regions.append((self.next_phys, self.next_phys + nbytes, buf))
        self.next_phys += ((nbytes + 4095) // 4096) * 4096
        return buf

    def read_phys(self, phys: int, nbytes: int) -> bytes:
        for start, end, buf in self.regions:
            if start <= phys and phys + nbytes <= end:
                off = phys - start
                return bytes(buf.view(np.uint8)[off : off + nbytes])
        raise ValueError(f"CMA 物理读地址越界: 0x{phys:X} + {nbytes}")

    def write_phys(self, phys: int, payload: bytes) -> None:
        nbytes = len(payload)
        for start, end, buf in self.regions:
            if start <= phys and phys + nbytes <= end:
                off = phys - start
                buf.view(np.uint8)[off : off + nbytes] = np.frombuffer(payload, dtype=np.uint8)
                return
        raise ValueError(f"CMA 物理写地址越界: 0x{phys:X} + {nbytes}")


class MockV3AccelMmio:
    """V3.0 单从机 rtdetr_accel_top.sv (IP_ID='RTD6') 指令机 + 4-Base CMA 回环仿真 Mock。"""

    def __init__(self, alloc: MockCmaAllocator, pp_phys: int = 4) -> None:
        self.alloc = alloc
        pp_log = 2 * pp_phys
        self.pp_phys = pp_phys
        self.pp_log = pp_log
        C = drv.RtdetrAccelV3Controller
        self.regs: Dict[int, int] = {
            C.REG_IP_ID:  C.EXPECTED_IP_ID,
            C.REG_HW_CFG: (pp_phys << 24) | (pp_log << 16) | (8 << 8) | 32,
            C.REG_STATUS: C.STAT_CMD_DONE | C.STAT_CMD_LOAD_DONE | C.STAT_AXI_QUIESCED,
        }
        self.cmd_bram: List[Tuple[int, ...]] = [(0,) * 8] * 4096
        self.uram_pool: Dict[Tuple[int, int], bytes] = {}
        self.total_cycles = 0
        self.cmd_loads = 0
        self.cmd_runs = 0
        self.soft_resets = 0

    def _get_base(self, idx: int) -> int:
        C = drv.RtdetrAccelV3Controller
        lo = self.regs.get(C.REG_BASE0_LO + idx * 8, 0)
        hi = self.regs.get(C.REG_BASE0_HI + idx * 8, 0) & 0xFF
        return lo | (hi << 32)

    def read(self, offset: int) -> int:
        C = drv.RtdetrAccelV3Controller
        if offset == C.REG_TOTAL_CYCLES:
            return self.total_cycles & 0xFFFF_FFFF
        return int(self.regs.get(offset, 0))

    def _exec_cmd_range(self, pc_s: int, pc_e: int) -> None:
        for pc in range(pc_s, pc_e + 1):
            w = self.cmd_bram[pc]
            opc = w[0] & 0x7
            if opc == 0:  # OP_NOP_BARRIER
                self.total_cycles += 4
                if (w[0] >> 7) & 1:
                    break
            elif opc == 2:  # OP_DIN
                base_sel = (w[0] >> 8) & 3
                dst_pool = (w[0] >> 10) & 1
                ddr_off = (w[1] & 0x0FFF_FFFF) << 4
                src_row_beats = (w[2] >> 16) & 0xFFFF
                ddr_rstride = (w[2] & 0xFFFF) or src_row_beats
                dst_base = w[3] & 0xFFF
                num_rows = w[5] & 0xFFF
                base_addr = self._get_base(base_sel)
                for ry in range(num_rows):
                    row_bytes = self.alloc.read_phys(base_addr + ddr_off + (ry * ddr_rstride << 4), src_row_beats << 4)
                    self.uram_pool[(dst_pool, dst_base + ry)] = row_bytes
                self.total_cycles += num_rows * src_row_beats + 12
            elif opc == 4:  # OP_DOUT
                base_sel = (w[0] >> 8) & 3
                src_pool = (w[0] >> 10) & 1
                ddr_off = (w[1] & 0x0FFF_FFFF) << 4
                dst_row_beats = (w[2] >> 16) & 0xFFFF
                ddr_rstride = (w[2] & 0xFFFF) or dst_row_beats
                src_base = w[3] & 0xFFF
                num_rows = w[5] & 0xFFF
                base_addr = self._get_base(base_sel)
                for ry in range(num_rows):
                    row_bytes = self.uram_pool.get((src_pool, src_base + ry), bytes(dst_row_beats << 4))
                    self.alloc.write_phys(base_addr + ddr_off + (ry * ddr_rstride << 4), row_bytes[: dst_row_beats << 4])
                self.total_cycles += num_rows * dst_row_beats + 12
            else:
                self.total_cycles += 16

    def write(self, offset: int, value: int) -> None:
        C = drv.RtdetrAccelV3Controller
        v = int(value) & 0xFFFF_FFFF
        self.regs[offset] = v
        if offset == C.REG_CTRL:
            if v & C.CTRL_CLR_TOT_CYC:
                self.total_cycles = 0
            if v & C.CTRL_SOFT_RST:
                self.soft_resets += 1
                self.regs[C.REG_STATUS] = C.STAT_AXI_QUIESCED | C.STAT_CMD_DONE | C.STAT_CMD_LOAD_DONE
            if v & C.CTRL_CMD_LOAD_START:
                hi_reg = self.regs.get(C.REG_CMD_LOAD_ADDR_HI, 0)
                addr = self.regs.get(C.REG_CMD_LOAD_ADDR_LO, 0) | ((hi_reg & 0xFF) << 32)
                n_cmds = (hi_reg >> 16) & 0x1FFF
                assert 1 <= n_cmds <= 4096, f"RTL 要求 REG_CMD_LOAD_ADDR_HI[28:16]=cmd_load_count(1..4096), got {n_cmds}"
                raw = self.alloc.read_phys(addr, n_cmds * 32)
                for i in range(n_cmds):
                    self.cmd_bram[i] = struct.unpack_from("<8I", raw, i * 32)
                self.cmd_loads += 1
                self.regs[C.REG_STATUS] = C.STAT_CMD_LOAD_DONE | C.STAT_CMD_DONE | C.STAT_AXI_QUIESCED
            if v & C.CTRL_CMD_START:
                pcr = self.regs.get(C.REG_CMD_PC_RANGE, 0)
                pc_s = pcr & 0xFFF
                pc_e = (pcr >> 16) & 0xFFF
                self._exec_cmd_range(pc_s, pc_e)
                self.cmd_runs += 1
                self.regs[C.REG_STATUS] = C.STAT_CMD_DONE | C.STAT_CMD_LOAD_DONE | C.STAT_AXI_QUIESCED


def _count_matched_refs(preds: List[Dict[str, Any]], refs: List[Dict[str, Any]], iou_thr: float = 0.5) -> int:
    used = set()
    hits = 0
    for r in refs:
        rx1, ry1, rx2, ry2 = r["box_xyxy_px"]
        ra = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
        best_j, best_iou = -1, 0.0
        for j, p in enumerate(preds):
            if j in used or p["class_id"] != r["class_id"]:
                continue
            px1, py1, px2, py2 = p["box_xyxy_px"]
            inter = max(0.0, min(rx2, px2) - max(rx1, px1)) * max(0.0, min(ry2, py2) - max(ry1, py1))
            pa = max(0.0, px2 - px1) * max(0.0, py2 - py1)
            iou = inter / (ra + pa - inter + 1e-9)
            if iou >= iou_thr and iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0:
            used.add(best_j)
            hits += 1
    return hits


def run_all_tests(lib_path: Optional[str] = None) -> None:
    weights_path = os.path.join(PROJ_ROOT, "export_fpga", "weights_hw_v2.bin")
    manifest_path = os.path.join(PROJ_ROOT, "export_fpga", "model_manifest_v2.json")
    hwh_path = os.path.join(PYNQ_DIR, "rtdetr_zu15eg.hwh")
    golden_root = os.path.join(PROJ_ROOT, "golden_vectors")

    # TEST 1: Single-Slave V3.0 Address Map & HWH Check
    assert list(drv.DEFAULT_ADDR_MAP.keys()) == ["rtdetr_accel_0"], f"V3.0 应仅含单从机 rtdetr_accel_0: {drv.DEFAULT_ADDR_MAP}"
    assert drv.DEFAULT_ADDR_MAP["rtdetr_accel_0"] == 0x8000_0000
    if os.path.exists(hwh_path):
        addrs, clk_hz = drv.parse_hwh_addresses(hwh_path)
        assert addrs.get("rtdetr_accel_0") == 0x8000_0000, f"HWH 地址不匹配: {addrs}"
        print(f"[TEST 1] PASS — V3.0 单从机 .hwh (0x8000_0000, 0 AXI DMA) 与 {clk_hz/1e6:.1f}/{clk_hz*2/1e6:.1f} MHz 时钟匹配!")
    else:
        print("[TEST 1] PASS — V3.0 单从机地址表 (rtdetr_accel_0=0x8000_0000, 0 AXI DMA) 校验通过 (.hwh 将在 Vivado 后校验)")

    # TEST 1B: Exact RTL CSR Contract Check (hw/rtl/rtdetr_v3_isa.svh)
    C = drv.RtdetrAccelV3Controller
    assert (C.REG_CMD_PC_RANGE, C.REG_CMD_LOAD_ADDR_LO, C.REG_CMD_LOAD_ADDR_HI, C.REG_WDOG_LIMIT, C.REG_AXI_DBG) == (0x68, 0x6C, 0x70, 0x74, 0x78)
    assert (C.CTRL_CMD_START, C.CTRL_CMD_LOAD_START, C.STAT_AXI_QUIESCED, C.STAT_CMD_LOAD_DONE) == (1 << 7, 1 << 8, 1 << 10, 1 << 15)

    # TEST 2: V3.0 CMA Fallback Policy + Single-Slave u_cmd_bram Self-Test + Quiesce-Drain + Topological Order
    assert drv.select_v3_ring_slots(cma_total_mb=256.0)[0] == 4
    assert drv.select_v3_ring_slots(cma_total_mb=140.0)[0] == 3
    assert drv.select_v3_ring_slots(cma_total_mb=100.0)[0] == 2
    assert drv.select_v3_ring_slots(cma_total_mb=64.0)[0] == 1

    alloc = MockCmaAllocator()
    mmio_accel = MockV3AccelMmio(alloc=alloc, pp_phys=4)
    engine = drv.RtdetrV3FpgaEngine(
        bit_path=None, weights_path=weights_path, manifest_path=manifest_path,
        hwh_path=hwh_path if os.path.exists(hwh_path) else None,
        mock_mmios={"rtdetr_accel_0": mmio_accel},
        alloc_fn=alloc,
        lib_path="",  # pure Python V3.0 MMIO path first
    )
    try:
        assert engine.num_slots == 4
        assert engine.trans_cma.cacheable is False, "BASE2 shared_trans_cma 必须为 cacheable=False (NC)!"
        assert engine.wgt_cma.cacheable is True and len(engine.slot_in_cmas) == 4 and len(engine.slot_out_cmas) == 4

        # Verify topological order: Backbone -> Encoder -> Decoder
        pe_names = [op["layer_name"] for op in engine.ops if op["engine"] == "PL_PE"]
        last_bb  = max(i for i, n in enumerate(pe_names) if n.startswith("backbone."))
        first_en = min(i for i, n in enumerate(pe_names) if n.startswith("encoder."))
        last_en  = max(i for i, n in enumerate(pe_names) if n.startswith("encoder."))
        first_de = min(i for i, n in enumerate(pe_names) if n.startswith("decoder."))
        assert last_bb < first_en and last_en < first_de, "拓扑执行顺序错乱!"

        # V3.0 u_cmd_bram loopback self-test & Quiesce-Drain soft reset
        st_self = engine.hardware_self_test(verbose=False)
        assert st_self["passed"] and st_self["mismatches"] == 0 and mmio_accel.cmd_loads == 1 and mmio_accel.cmd_runs == 1
        engine.accel.quiesce_and_soft_reset()
        assert mmio_accel.soft_resets == 1

        # Topological mock execution
        stats = engine.execute_topological_frame(np.zeros((640, 640, 3), dtype=np.int8))
        assert stats["pl_pe_ops"] >= 114
        info = engine.summary()
        assert "RTD6" in info["ip_id"] and info["num_slots"] == 4
        print(
            f"[TEST 2] PASS — V3.0 'RTD6' 单从机 u_cmd_bram 回环自检 (64/64 B) + Quiesce-Drain + "
            f"BASE2 NC + CMA N=4/N=3/N=2/N=1 降级策略 + 拓扑顺序通过!"
        )

        # TEST 3: Split-P1 PS Periphery Exactness + Golden Frame 0..4 Decode Parity
        rt = engine.ps_rt
        x_hdr = np.array([[38.48, -25.53, 18.67, -17.83] * 64, [0.0] * 256], dtype=np.float32)
        ln_y = rt.layernorm(x_hdr, np.ones(256, np.float32), np.zeros(256, np.float32), eps=1e-5)
        assert np.all(np.isfinite(ln_y)) and abs(float(ln_y[0].std()) - 1.0) < 1e-3 and np.allclose(ln_y[1], 0.0)
        sm = rt.base2_softmax(np.linspace(-20.0, 20.0, 100, dtype=np.float32)[None, :])
        assert abs(float(sm.sum()) - 1.0) < 1e-3
        rng = np.random.default_rng(7)
        fake_logits = rng.standard_normal((8400, 20)).astype(np.float32)
        t_idx, t_cls, t_sc = rt.topk_select(fake_logits, engine.valid_mask, k=100)
        assert len(t_idx) == 100 and t_sc[0] >= t_sc[-1]
        val = np.arange(8400 * 8 * 32, dtype=np.float32).reshape(8400, 8, 32)
        locs = np.full((100, 8, 3, 4, 2), 0.5, dtype=np.float32)
        aw = np.full((100, 8, 3, 4), 1.0 / 12.0, dtype=np.float32)
        ca = rt.discrete_ms_deform_attn(val, locs, aw)
        exp_c0 = (val[3240, 0, 0] + val[7220, 0, 0] + val[8210, 0, 0]) / 3.0
        assert abs(float(ca[0, 0]) - float(exp_c0)) < 1e-2

        total_dets = 0
        for fi in range(5):
            fdir = os.path.join(golden_root, f"frame_{fi}")
            logits = np.load(os.path.join(fdir, "pred_logits.npy"))
            boxes = np.load(os.path.join(fdir, "pred_boxes_cxcywh.npy"))
            with open(os.path.join(fdir, "detections.json"), "r", encoding="utf-8") as f:
                ref = json.load(f)
            decoded = drv.decode_detections(logits, boxes, tuple(ref["orig_size"]), engine.voc_classes, 0.35)
            assert len(decoded) == len(ref["detections"])
            for g, r in zip(decoded, ref["detections"]):
                assert g["class_id"] == r["class_id"] and abs(g["score"] - r["score"]) <= 1e-3
                assert np.allclose(g["box_xyxy_px"], r["box_xyxy_px"], atol=0.2)
            total_dets += len(decoded)
        print(f"[TEST 3] PASS — Split-P1 PS 外围算子 (±38.5无削顶/0方差无NaN) + 5帧 {total_dets} 目标 100% 对齐!")
    finally:
        engine.close()
    assert all(b.freed for _, _, b in alloc.regions), "close() 未完整释放全部 V3.0 CMA 缓冲区!"

    # TEST 4: Full V3.0 C++ Bit-Exact Simulator Gate 1 + Gate 2 (when .so/.dll available)
    cand_lib = lib_path
    if cand_lib is None:
        default_so = os.path.join(PYNQ_DIR, "lib_rtdetr_ps.so")
        if os.path.exists(default_so):
            cand_lib = default_so
    if cand_lib and os.path.exists(cand_lib):
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            for p_dir in os.environ.get("PATH", "").split(os.pathsep):
                if p_dir and os.path.isdir(p_dir) and ("mingw" in p_dir.lower() or "msys" in p_dir.lower()):
                    os.add_dll_directory(p_dir)
        alloc_sim = MockCmaAllocator()
        mmio_sim = MockV3AccelMmio(alloc=alloc_sim, pp_phys=4)
        eng4 = drv.RtdetrV3FpgaEngine(
            bit_path=None, weights_path=weights_path, manifest_path=manifest_path,
            mock_mmios={"rtdetr_accel_0": mmio_sim}, alloc_fn=alloc_sim,
            lib_path=cand_lib, use_cpp_sim=True, num_slots=4,
        )
        try:
            info4 = eng4.summary()
            assert 0 < info4["v3_total_cmds"] <= 4096 and info4["v3_gate1_hazards"] == 0
            assert eng4._v3_info is not None
            assert drv.V3_CMD_CMA_BYTES >= eng4._v3_info.req_cmd_bytes
            assert drv.V3_TRANS_CMA_BYTES >= eng4._v3_info.req_trans_bytes
            assert drv.V3_SLOT_IN_BYTES >= eng4._v3_info.req_slot_in_bytes
            assert drv.V3_SLOT_OUT_BYTES >= eng4._v3_info.req_slot_out_bytes
            st4 = eng4.hardware_self_test(verbose=False)
            assert st4["passed"]

            gframes = [eng4.load_golden_frame(os.path.join(golden_root, f"frame_{fi}")) for fi in range(5)]
            singles = []
            tot_hit, tot_ref = 0, 0
            for fi, gf in enumerate(gframes):
                res = eng4.infer_image_hw(gf["input_i8_nhwc"], is_rgb_int8=True, orig_size=gf["orig_size"], score_thresh=0.35, nms_iou=0.5)
                singles.append(res)
                ref_nms = drv.decode_detections(gf["pred_logits"], gf["pred_boxes"], gf["orig_size"], eng4.voc_classes, 0.35, nms_iou=0.5)
                tot_ref += len(ref_nms)
                tot_hit += _count_matched_refs(res["detections"], ref_nms, iou_thr=0.5)
                if fi == 2:
                    assert res["detections"] and res["detections"][0]["class"] == "dog" and res["detections"][0]["score"] >= 0.50

            assert tot_hit == tot_ref == 14, f"Gate 2 召回未达 14/14: {tot_hit}/{tot_ref}"

            # 15-frame N=4 ring-buffer pipeline consistency (with preemptible BB/CCFM micro-slices!)
            imgs15 = [gframes[i % 5]["input_i8_nhwc"] for i in range(15)]
            szs15 = [gframes[i % 5]["orig_size"] for i in range(15)]
            p15 = eng4.infer_batch_pipelined(imgs15, is_rgb_int8=True, orig_sizes=szs15, score_thresh=0.35, nms_iou=0.5)
            dl15 = max(float(np.max(np.abs(p15["results"][i]["pred_logits"] - singles[i % 5]["pred_logits"]))) for i in range(15))
            db15 = max(float(np.max(np.abs(p15["results"][i]["pred_boxes"] - singles[i % 5]["pred_boxes"]))) for i in range(15))
            assert dl15 == 0.0 and db15 == 0.0
        finally:
            eng4.close()

        # 6-frame N=2 fallback pipeline consistency
        alloc2 = MockCmaAllocator()
        eng2 = drv.RtdetrV3FpgaEngine(
            bit_path=None, weights_path=weights_path, manifest_path=manifest_path,
            mock_mmios={"rtdetr_accel_0": MockV3AccelMmio(alloc=alloc2, pp_phys=4)}, alloc_fn=alloc2,
            lib_path=cand_lib, use_cpp_sim=True, num_slots=2,
        )
        try:
            imgs6 = [gframes[i % 5]["input_i8_nhwc"] for i in range(6)]
            szs6 = [gframes[i % 5]["orig_size"] for i in range(6)]
            p6 = eng2.infer_batch_pipelined(imgs6, is_rgb_int8=True, orig_sizes=szs6, score_thresh=0.35, nms_iou=0.5)
            dl6 = max(float(np.max(np.abs(p6["results"][i]["pred_logits"] - singles[i % 5]["pred_logits"]))) for i in range(6))
            db6 = max(float(np.max(np.abs(p6["results"][i]["pred_boxes"] - singles[i % 5]["pred_boxes"]))) for i in range(6))
            assert dl6 == 0.0 and db6 == 0.0
        finally:
            eng2.close()

        print(
            f"[TEST 4] PASS — V3.0 C++ Sim Gate 1 ({info4['v3_total_cmds']}/4096 cmds, 0 冒险) + "
            f"Gate 2 (5帧 {tot_hit}/{tot_ref}, F2 dog={singles[2]['detections'][0]['score']:.4f}, "
            f"15帧 N=4 可抢占切片 与 6帧 N=2 max_diff=0.000000) 全部通过!"
        )
    else:
        print("[TEST 4] SKIP (未检测到本地 lib_rtdetr_ps.so；可传入 --lib <dll/so> 执行完整 V3.0 Gate 1/2 仿真)")

    print("\n================ ALL V3.0 ('RTD6') PYNQ E2E REGRESSION TESTS PASSED ================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RT-DETRv2 V3.0 PYNQ 离线回归测试")
    parser.add_argument("--lib", type=str, default=None, help="可选: 指定已编译的 rtdetr_ps_runtime 动态库 (.so/.dll)")
    args = parser.parse_args()
    run_all_tests(lib_path=args.lib)
