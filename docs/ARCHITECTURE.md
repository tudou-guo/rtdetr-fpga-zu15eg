# RT-DETRv2-R18 FPGA V3.0 (`"RTD6"`) 架构与软硬协同设计文档

本文档汇总 `rtdetr-fpga-zu15eg` 的核心算法改造、V3.0 (`"RTD6"`) FPGA 自治微指令微架构、存储与总线设计，以及 PYNQ-ZU15EG 上的 PS/PL 异构协同优化细节。所有硬件资源与时序数据均以 Vivado 2021.1 `xczu15eg-ffvb1156-2-i` 布局布线报告及实片测试为准。

---

## 1. 算法侧硬件友好改造（`algorithm/`）

直接将原生 PyTorch RT-DETRv2 部署到边缘 FPGA 会面临四大瓶颈：`400×400` 全局 Self-Attention、浮点双线性插值 Deformable Grid Sample、非线性 Softmax/LayerNorm 以及约 80 MB FP32 权重带来的片外带宽墙。本项目通过四阶段渐进改造解决上述问题：

1. **Stage 1 — Baseline (`train_pipeline.py --stage baseline`)**
   - 将官方 COCO-80 预训练权重 `rtdetrv2_r18vd_dsp_3x_coco.pth` 按精确类别映射（`data/class_mapping.json`）迁移至 PASCAL VOC-20，建立 FP32 Teacher 基线（VOC Test mAP@0.5 = `85.75%`，`60.57 GOPs`）。
2. **Stage 2 — 硬件化结构替换 (`--stage lfm_hw`)**
   - 用 **2D LFM（Double-Gated 7×7 Depthwise Conv + 通道门控）** 替换 AIFI Transformer 编码器，消除平方复杂度空间注意力；
   - 启用 **Top-K=100 优先剪枝**（`patch_decoder_topk_first`），仅对 Top-100 编码器 Token 执行 3 层 `enc_bbox_head` MLP 与 3 层 Decoder；
   - 启用 RT-DETRv2 离散格点采样（消除浮点双线性插值）。3 Epoch 蒸馏恢复后 VOC Test mAP@0.5 仍达 `83.44%`。
3. **Stage 3 — RepFold + 100% 严格 2:4 输入通道稀疏 (`--stage sparse24`)**
   - 无损折叠全部 `RepVggBlock` 多分支为单路 3×3 卷积；
   - 通过 SR-STE 与掩码锁定，对全部符合条件的卷积/线性层施加 **100% 严格 2:4 输入通道结构化稀疏**（每 4 个连续输入通道精确保留 2 个非零值，`4,968,192 / 4,968,192` 组 100% 合规），有效算力直接腰斩至 `28.37 GOPs`。
4. **Stage 4 — Conv+BN 折叠 + W4A8/W8A8 QAT + 硬件非线性近似 (`--stage qat_w4a8`)**
   - 无损折叠全部 Conv+BN；
   - 2:4 稀疏主力层采用对称 INT4 权重（`[-7, +7]`）+ INT8 激活，首尾/敏感层保留对称 INT8 权重（`[-127, +127]`，严格杜绝 `-128` 以保证 8 级 DSP 级联无溢出）；
   - 将 Softmax 替换为移位友好的 **Base-2 近似**，LayerNorm 替换为定点友好近似；
   - `export_fpga_v2.py` 按 `(k_iter, g=0..3, oc=0..31)` 组主序预分块打包生成 `weights_hw_v2.bin`（`7.87 MB`）和 `model_manifest_v2.json`，离线预计算 48-bit `b_M_rnd = int64(bias)*M + half` 与偏移二进制 SiLU LUT，驱动端零重排。

---

## 2. FPGA V3.0 (`"RTD6"`) 微架构规格（`hw/rtl/`）

### 2.1 参数化双档位与实测资源

RTL 通过单参数 `PP_PHYS` 支持两种硬件并行度（默认比特流采用 `B1-b`，为片上其余视觉/显示外设预留 84% DSP 与 77% LUT）：

| 配置档位 | `PP_PHYS` | 逻辑吞吐 `(PP, ICP_nz, OCP)` | DSP48E2 | CLB LUT | URAM288 | BRAM36 | 时钟 (`clk_1x / clk_2x`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1-b`（V3.0 默认已验证）** | `4` | `(8, 8, 32)` | **560 (15.87%)** | **76,841 (22.52%)** | **64 (57.14%)** | **98 (13.17%)** | **`250 / 500 MHz`** (`WNS = +0.045 ns`) |
| **`C1-b`（高吞吐扩展档）** | `8` | `(16, 8, 32)` | ~1,104 (31.3%) | ~65K–95K | 64 (57.14%) | ~92–104 | `250 / 500 MHz`（兜底 `225 / 450`） |

### 2.2 250 / 500 MHz 零偏斜双频时钟树（`rtdetr_clk_gen.sv`, `rtdetr_v25.xdc`）

- PS8 `pl_clk0 = 100.000 MHz`（IOPLL `1500 MHz / 15` 精确整数分频）。
- 单颗 `MMCME4_ADV` 产生 500 MHz VCO 输出（`MMCM_MULT = 10.0`, `CLKOUT0_DIVIDE_F = 2.0`）。
- 强制采用双匹配 `BUFGCE_DIV` 并绑定同一 `CLOCK_DELAY_GROUP = "rtdetr_dsp_clk_grp"`：
  - `u_bufg_clk2x`: `BUFGCE_DIV(1)` → `clk_2x = 500 MHz`（仅驱动 DSP48E2 级联阵列及紧凑 2:4 局部选择器）
  - `u_bufg_clk1x`: `BUFGCE_DIV(2)` → `clk_1x = 250 MHz`（驱动控制逻辑、URAM/BRAM、AXI4 Master、重量化与向量单元，零异步 CDC）

### 2.3 8 级 DSP48E2 硅片级联与 2:4 稀疏直选（`dsp48e2_cascade_chain.sv`, `pe_tile_core_v2.sv`）

- 利用 `DSP48E2` 内部 27-bit 预加器 `AD = (a1 << 18) + a0` 一次同时乘 2 个 INT8 像素与同一权重 `B`，配合 **500 MHz 2× Double-Pumping**，单颗 DSP48E2 在每个 250 MHz 周期完成 **4 次真实 MAC（2:4 稀疏等效 8 次 MAC）**。
- 8 颗 DSP48E2 通过硬连线 `PCOUT → PCIN` 构成 8 级硅片级联链，彻底消除外部加法树 LUT/CARRY8 开销；在对称 `[-127, +127]` 约束下，8 级最大累加和 `8 × 127 × 127 = 129,032 ≤ 131,071 (2^17 - 1)`，18-bit 低通道 100% 无损，链尾仅将 `P[17]` 借位折入 `CARRY8.CI`。
- **单 DSP 48-bit 重量化器**：单颗 `DSP48E2` 直接执行 `P[47:0] = acc[26:0] * M[17:0] + C[47:0]`（`C = int64(bias)*M + half` 离线预计算），下一拍桶形右移并饱和截断至 INT8 或 INT16（`out_i16_en` 旁路覆盖全部 INT16 Linear 层），彻底解决 `conv1_1` 大偏置溢出问题。

### 2.4 16-DSP 统一向量后处理（`vec_post_unit.sv`）

以 16 颗流水 `DSP48E2` 统一支撑卷积外围密集向量算子：
- `GATE_MUL`：LFM 门控逐元素乘；
- `DW7x7`：深度可分离 7×7 滑窗卷积；
- `RES_DUAL`：双尺度残差融合 `(a*M_a + b*M_b + rnd) >>> sh` + 可选 ReLU（解决残差双支路量化尺度失配）；
- `MAXPOOL / AVGPOOL`：`3×3 MaxPool s=2` 与 `2×2 AvgPool s=2`（含 `AVG_I16`）；
- `LUT16` 与 `ArgMax20`：硬件 256 项查表激活融合与 20 类最大得分规约（将 `8400×20` INT16 写回流量由 `336 KB` 降至 `33.6 KB`）。

### 2.5 64-URAM 16-Bank 乒乓特征池与零外部 DMA 自治指令机（`onchip_mem_subsys_v2.sv`, `rtdetr_v3_axi_master.sv`, `rtdetr_accel_top.sv`）

- **片上特征池**：64 块 URAM288 划分为 Ping / Pong 两池（各 1 MB），每池 `16 Bank × 4096×128-bit`（`CASCADE_HEIGHT=1, READ_LATENCY_B=2`），通过 1 门异或交织映射在 `stride=1` 与 `stride=2` 下均实现 PE 读、PE 写、HP1 预取、HP2 写回 4 路并发零冲突；4 级 Stem 与 CSPRepLayer 实现全片上流式融合。
- **0 外置 AXI DMA 自治执行**：
  - 整个 Block Design 仅有 1 个 AXI-Lite 控制从机 `rtdetr_accel_0 @ 0x8000_0000`（`IP_ID = 0x5254_4436` `"RTD6"`），无任何 Xilinx AXI DMA IP 或 HP SmartConnect。
  - 内部集成 **3 路 128-bit Direct AXI4 Master**（40-bit 地址，最大 Burst 64），1:1 直连 PS8 `S_AXI_HP0_FPD`（权重/LUT/微指令）、`S_AXI_HP1_FPD`（2D 特征输入 + 硬件 RGB3 打包 + Up2x + ValidMask）、`S_AXI_HP2_FPD`（2D 特征输出 + ArgMax20）。
  - 片上 `4096×256-bit` 微指令缓存 `u_cmd_bram` 一次载入整网 **3,762 条微指令**，由硬件 4 引擎 Scoreboard（`W / DIN / C / DOUT`）自动同步数据依赖与并发执行，支持 `pc_start..pc_end` 任意区间发射与 Quiesce-Drain 安全软复位。

---

## 3. PS/PL 异构协同与性能优化演进（`pynq/`）

### 3.1 4-Base CMA 内存模型

运行时采用 4 个固定物理基址寄存器（`BASE0..BASE3`）支撑多槽无锁流水：
- `BASE0`：只读静态池（`weights_hw_v2.bin` + 64 KB LUT / `valid_mask` 池）；
- `BASE1`：每槽输入缓冲（5.50 MB/槽，cacheable）；
- `BASE2`：PL 私有共享中转池（9.00 MB，non-cacheable）；
- `BASE3`：每槽输出缓冲（11.00 MB/槽，cacheable）。

根据板端 `/proc/meminfo` 中 `CmaTotal` 自动选择最优槽数：`≥ 160 MB` 自动启用 `N=4`（匹配 4 核 A53），较低内存时自动安全降级至 `N=3 / N=2 / N=1`。

### 3.2 真芯片性能调优三阶段（640×640）

| 优化阶段 | 核心改进手段 | 实测吞吐 | 均帧耗时 | PL 利用率 |
| :--- | :--- | :---: | :---: | :---: |
| **Phase 1：初上板基线** | V3.0 指令机全链路跑通，PS 端标量 C++ 执行 MHA/DW7×7/LN | `12.07 FPS` | `82.8 ms` | `60.2%` |
| **Phase 2：ARMv8 NEON 重写** | 4-Query L1 分块 MHA、16ch 寄存器分块 DW7×7、4 路并行 Base-2 Exp、连续 Tile 解包 | `15.12 FPS` | `66.1 ms` | `73.7%` |
| **Phase 3：可抢占微切片 + `N=4` 流水** | 不改一行 RTL，利用 `pc_start..pc_end` 将 `BB (31.6 ms)` 与 `CCFM (13.6 ms)` 切成 **23 个 `1.4–3.5 ms` 可抢占微切片** + 4 级优先级调度 + `N=4` Ring-Buffer | **`18.76 FPS`** | **`53.3 ms`** | **`92.3%`** |

---

## 4. 验证门控体系（0-ULP 逐比特保证）

1. **Redline 不可变性审计（`run_v3_xsim_gates.py`）**：SHA-256 锁定 5 个已过 500 MHz 时序的核心文件（`dsp48e2_cascade_chain.sv`、`pe_tile_core_v2.sv`、`onchip_mem_subsys_v2.sv`、`rtdetr_clk_gen.sv`、`rtdetr_v25.xdc`）。
2. **Gate 1 — 静态微指令冒险审计**：C++ 编译器自动检查 3,762 条微指令的 URAM Bank/Pool 读写冲突，确保 `0` 冒险、`≤ 4096` 条。
3. **Gate 2 — 比特精确全网回归（`test_pynq_mock.py`）**：离线比特级仿真校验 5 帧 Golden 与多槽流水逐比特一致（`max_diff = 0.000000`）。
4. **Gate 3 — AXI4 协议压测（`tb_v3_axi_stress.sv`）**：验证 4 KB 边界拆分、40-bit `DDR_HIGH/LOW`、BVALID 屏障、在途 `SOFT_RST` Quiesce-Drain 恢复与看门狗/SLVERR 处理。
5. **Gate 4 — 微指令链回放（`tb_v3_cmd_chain.sv`）**：覆盖 Stem RGB3+MaxPool、双尺度残差、CCFM Up2x+LUT16、ValidMask、ArgMax20 与 Decoder FFN 真实权重切片回放。
6. **Post-Route 网表审计（`build_system.tcl`）**：布局布线后自动核查全部 16 组 URAM 写使能 LUT 无重复输入引脚（`dup_err = 0`）。

---

## 5. 已知边界与演进方向

- **PS/PL 协同架构**：93%+ 乘加运算在 PL 完成（`48.6 ms`），但 LFM `DW7×7`、Encoder `LayerNorm` 与 Decoder `MHA/Deformable` 运行在 4 核 ARM NEON 上（约 `19 ms`），因此需在连续视频流开启 `N=4` 流水以隐藏 PS 延迟（单帧串行延迟 `73–80 ms`，流水稳态吞吐 `18.76 FPS`）。
- **权重训练周期**：当前原型 Stage 4 仅运行 1 Epoch 快速微调验证闭环，延长蒸馏 QAT 周期即可无损替换权重提升 mAP。
- **算力扩容路线**：将 `build_system.tcl` 中 `pp_phys` 由 `4` 切换为 `8`（`C1-b`，`1,104 DSP = 31.3%`），即可进一步把吞吐推向 `35–40+ FPS`。
