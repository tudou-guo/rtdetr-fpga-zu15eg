# RT-DETRv2-R18 FPGA 软硬协同硬件加速系统（XCZU15EG V3.0 `"RTD6"`）

面向 **Xilinx Zynq UltraScale+ XCZU15EG (`xczu15eg-ffvb1156-2-i`)** 的 **RT-DETRv2-R18** 端到端 Transformer 目标检测器全栈开源实现，覆盖 **PyTorch 4 阶段硬件友好压缩与量化导出**、**500 MHz 双频 2:4 稀疏自治微指令 FPGA 加速器 RTL**、**Vivado Tcl 一键重建脚本** 以及 **PYNQ-ZU15EG ARM64 NEON + 可抢占多槽异构流水运行时**。

> **核心实测结果（XCZU15EG 实片核验）**：
> 仅消耗芯片 **15.87% DSP（560 颗）**、**22.52% LUT（76,841）** 与 **7.34 W 整片功耗**，在 **0 颗外置 AXI DMA**、**250 MHz / 500 MHz 双频（Post-Route `WNS = +0.045 ns`, 0 违例）** 下，640×640 分辨率连续视频流实测达到 **`18.76 FPS`**（PL 硬件利用率 **`92.3%`**），且真芯片与软件定点仿真误差严格 **`0.000000`（0-ULP 逐比特一致）**。

---

## 系统全景架构

```mermaid
flowchart LR
    subgraph ALG["1. 算法硬件友好改造 (algorithm/)"]
        A1["RT-DETRv2-R18\n60.57 GOPs / FP32"] --> A2["2D LFM 替代 AIFI\n+ Top-100 + 离散采样"]
        A2 --> A3["RepFold + 100% 严格\n2:4 稀疏 (-50% 算力)"]
        A3 --> A4["BNFold + W4A8/W8A8 QAT\n+ Base-2 Softmax\n7.87 MB 预分块权重"]
    end

    subgraph PL["2. FPGA V3.0 'RTD6' 自治硬件 (hw/rtl/)"]
        B1["u_cmd_bram 微指令机\n3,762 条 256-bit 指令\n0 外置 AXI DMA"] --> B2["560 颗 500MHz 双频 DSP\n8 级 PCOUT→PCIN 级联\n原生 2:4 稀疏解码"]
        B2 --> B3["64 块 URAM 双池乒乓\nStem/CSPRep 片上融合\nRES_DUAL / LUT16 / ArgMax20"]
    end

    subgraph PS["3. PS+PL 异构协同运行时 (pynq/)"]
        C1["ARMv8 NEON+OpenMP\nMHA / DW7x7 / LayerNorm"] --> C2["BB/CCFM 23 段可抢占微切片\n消除车队效应"]
        C2 --> C3["N=4 Ring-Buffer 流水\n18.76 FPS / 92.3% PL 利用率\n0-ULP 逐比特一致"]
    end

    ALG --> PL --> PS
```

---

## 核心技术亮点

1. **算法侧 4 阶段硬件协同手术（`algorithm/`）**
   - **2D LFM 双门控大核卷积替代 AIFI**：消除 `400×400` 空间自注意力矩阵，3 Epoch 恢复即可保持 `83.44%` VOC Test mAP@0.5。
   - **100% 严格 2:4 输入通道结构化稀疏**：先无损折叠 RepVGG 分支，再强制每 4 通道精确置零 2 通道（全网 `4,968,192 / 4,968,192` 组 100% 合规），有效算力由 `56.40` 降至 `28.37 GOPs`。
   - **Conv+BN 折叠 + W4A8/W8A8 混合低比特量化**：配合 Base-2 Softmax 与硬件友好 LayerNorm，组主序预分块权重包仅 **`7.87 MB`**（`weights_hw_v2.bin`）。
   - **架构与权重完全解耦**：由于 PL 为通用微指令机，后续拉满 QAT 周期或更换自定义数据集权重时，**无需修改 RTL、无需重新综合比特流**，替换 `weights_hw_v2.bin` 即可热升级。

2. **V3.0 `"RTD6"` 自治微指令硬件加速器（`hw/rtl/`）**
   - **零外置 AXI DMA**：单 IP 集成 **3 路 128-bit Direct AXI4 Master**（直连 PS8 `HP0/HP1/HP2`，保留 `HP3` 100% 空闲）与 **4 并发硬件引擎（W / DIN / C / DOUT）**，以及 `4096×256-bit` 片上指令缓存 `u_cmd_bram`。整网编译为 **3,762 条微指令** 一次载入，Backbone/CCFM 全程硬件 Scoreboard 自治执行。
   - **250/500 MHz 双频 DSP48E2 硅片级联**：基于单 `MMCME4_ADV` + 匹配双 `BUFGCE_DIV(1)/(2)` 时钟树，8 级 `PCOUT→PCIN` 硬连线级联 + 2:4 稀疏直选，消除外部加法树；仅用 **560 颗 DSP（15.87%）** 即完成全网 114 个硬件层计算，且支持单参数 `PP_PHYS=4→8` 扩展至 `1,104 DSP (31.3%)`。
   - **64-URAM 16-Bank 无冲突片上融合 + 16-DSP 统一向量单元**：XOR 交织映射实现 4 路并发零冲突；4 级 Stem 与 CSPRepLayer 全片上流式融合；硬件内建 `PACK_RGB3`、`RES_DUAL`、`LUT16` 与 `ArgMax20`（将 `8400×20` 分类得分写回流量由 `336 KB` 压至 `33.6 KB`）。

3. **ARM64 NEON + 可抢占 `N=4` 环形流水运行时（`pynq/`）**
   - `rtdetr_ps_runtime.cpp` 集成 C++ 微指令编译器、Gate 1 静态冒险审计器（**0 冒险**）与 ARMv8 NEON+OpenMP 算子核（4-Query L1 分块 MHA、16ch 寄存器分块 DW7×7、4 路并行 Base-2 Exp）。
   - 将长耗时 `BB (31.6 ms)` 与 `CCFM (13.6 ms)` 按零 URAM 依赖边界切分为 **23 个 `1.4–3.5 ms` 可抢占微切片**，配合 4 级优先级调度与 `N=4` Ring-Buffer，将实片吞吐由初版 `12.07 FPS (60.2% PL)` 推升至 **`18.76 FPS (92.3% PL)`**。

---

## 经实测核验的性能与资源汇总

### 1. 硬件资源、时序与功耗（Vivado 2021.1 Post-Route，详见 `hw/vivado/reports/`）

| 指标 | 已使用 | 芯片总量 (`XCZU15EG`) | 占比 / 状态 |
| :--- | :---: | :---: | :---: |
| **DSP48E2** | **560** | 3,528 | **15.87%** |
| **CLB LUTs** | **76,841** | 341,280 | **22.52%** |
| **CLB Registers (FF)** | **101,272** | 682,560 | **14.84%** (`0` Latch) |
| **Block RAM Tile (BRAM36)** | **98** | 744 | **13.17%** |
| **UltraRAM (URAM288)** | **64** | 112 | **57.14%** |
| **MMCM / BUFGCE_DIV** | **1 / 2** | 4 / 16 | 250 MHz (`clk_1x`) / 500 MHz (`clk_2x`) |
| **Post-Route Timing** | `WNS = +0.045 ns` | `WHS = +0.010 ns` | **`TNS = 0` / `THS = 0` / `0` 违例** |
| **整片估算功耗** | **7.342 W** | — | PS8 `2.91 W` + PL 动态 `3.57 W` + 静态 `0.86 W` |

### 2. ZU15EG 真芯片推理吞吐（640×640）

| 运行模式 | 实测速度 | 均帧耗时 | PL 利用率 | 真片 vs 仿真最大误差 |
| :--- | :---: | :---: | :---: | :---: |
| 单帧串行（`1F`） | `12.5–13.6 FPS` | `73.4–80.0 ms`（PL `48.6 ms` / 纯算 `37.9 ms`） | `60.2%` | `0.000000` (0-ULP) |
| 连续视频流水（`N=4`, 15 帧） | `17.85 FPS` | `56.0 ms` | `86.8%` | `0.000000` (0-ULP) |
| **连续视频稳态（`N=4`, 60 帧）** | **`18.76 FPS`** | **`53.3 ms`** | **`92.3%`** | **`0.000000` (0-ULP)** |

### 3. 四阶段算法压缩与精度曲线（PASCAL VOC-20，单张 8 GB GPU 快速原型验证）

| 阶段 | 核心改造 | 微调轮数 | VOC Val mAP@0.5 | VOC Test mAP@0.5 | 有效计算量 / 权重体积 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1 Baseline** | COCO-80 预训练迁移 VOC-20 (FP32) | 6 Epochs | `85.00%` | **`85.75%`** | `60.57 GOPs` / `20.05M` |
| **Stage 2 LFM-HW** | 2D LFM 替代 AIFI + Top-100 + 离散采样 | 3 Epochs | `82.13%` | **`83.44%`** | `57.39 GOPs` / `20.60M` |
| **Stage 3 2:4 Sparse** | RepFold + 100% 严格 2:4 输入稀疏 | 3 Epochs | `74.99%` | **`77.28%`** | `28.37 Eff GOPs` (`50%` 稀疏) |
| **Stage 4 W4A8 QAT** | BNFold + W4A8/W8A8 QAT + Base-2 Softmax | 1 Epoch | `66.94%` *(PTQ `63.42%`)* | **FakeQuant `69.11%` / 真片定点 `66.43%`** | **`7.87 MB`**（含索引与参数） |

> **说明**：Stage 4 当前为 1 Epoch 快速架构闭环验证态（单卡 8 GB 显存下从 PTQ `63.42%` 单轮拉回 `+3.52%`）；由于 Stage 2 已验证硬件化架构本身可达 `83.44%`，在多卡环境延长至 36–72 Epoch 蒸馏 QAT 后，可直接导出新的 `weights_hw_v2.bin` 替换部署，无需重编 FPGA。详细指标见 [`docs/pipeline_metrics.json`](docs/pipeline_metrics.json)。

---

## 仓库目录结构

```text
rtdetr-fpga-zu15eg/
├── README.md                              # 项目总览与全栈使用指南
├── LICENSE                                # MIT 开源协议
├── requirements.txt                       # PyTorch 算法与导出依赖
├── data/
│   └── class_mapping.json                 # VOC-20 <-> COCO-80 精确类别映射表
├── docs/
│   ├── ARCHITECTURE.md                    # V3.0 "RTD6" 硬件微架构、ISA 与软硬协同深度文档
│   ├── RELEASE_ASSETS.md                  # GitHub Releases 二进制产物说明（.bit / .hwh / 权重）
│   └── pipeline_metrics.json              # 4 阶段训练/压缩实测 JSON 指标
├── algorithm/                             # PyTorch 4 阶段训练、2:4 剪枝、W4A8 QAT 与定点导出
│   ├── prepare_voc_coco.py                # PASCAL VOC XML -> COCO JSON 数据集转换工具
│   ├── dataset_voc.py                     # VOC-20 Dataset 与 COCOeval 评估封装
│   ├── hw_modules.py                      # 2D LFM、2:4 SR-STE、W4A8 QAT、Base-2 Softmax、HW LayerNorm
│   ├── model_builder.py                   # RT-DETRv2-R18 构建、RepFold、Conv+BN 折叠与算力分析
│   ├── train_pipeline.py                  # 4 阶段端到端训练与压缩主流程
│   ├── export_fpga_v2.py                  # V2.5/V3.0 组主序预分块二进制导出器与 0-ULP 整数仿真器
│   └── test_smoke.py                      # 全流程 GPU 冒烟测试（含 2:4 打包/解包校验）
├── hw/
│   ├── rtl/                               # V3.0 "RTD6" 核心 SystemVerilog/Verilog RTL 与仿真测试平台
│   │   ├── rtdetr_v3_isa.svh              # 256-bit V3.0 微指令与 CSR 寄存器定义
│   │   ├── dsp48e2_cascade_chain.sv       # 8 级 500MHz DSP48E2 PCOUT->PCIN 硅片级联链
│   │   ├── pe_tile_core_v2.sv             # 双频 2:4 稀疏 PE 阵列与单 DSP 48-bit 重量化器
│   │   ├── vec_post_unit.sv               # 16-DSP 统一向量后处理（LFM/ResAdd/Pool/LUT16/ArgMax20）
│   │   ├── onchip_mem_subsys_v2.sv        # 64-URAM 16-Bank XOR 交织双池与 BRAM 权重/索引池
│   │   ├── rtdetr_v3_axi_master.sv        # 3 路 128-bit Direct AXI4 Master（0 外置 DMA）
│   │   ├── rtdetr_accel_top.sv            # V3.0 顶层：4096×256b u_cmd_bram 与 4 引擎 Scoreboard
│   │   ├── rtdetr_accel_wrapper.v         # Vivado IP Integrator Verilog-2001 封装壳
│   │   ├── rtdetr_clk_gen.sv              # MMCME4_ADV + 匹配 BUFGCE_DIV(1)/(2) 双频时钟发生器
│   │   ├── rtdetr_clk_gen_wrapper.v       # 时钟发生器 Verilog-2001 封装壳
│   │   ├── tb_v3_axi_stress.sv            # Gate 3：AXI4 协议断言与 Quiesce-Drain 压力测试台
│   │   ├── tb_v3_cmd_chain.sv             # Gate 4：微指令链定向 + 真实权重切片回放测试台
│   │   ├── tb_v25_micro.sv                # V2.5 PE/重量化/VecPost 微架构测试台
│   │   ├── run_v3_xsim_gates.py           # Vivado xsim Gate 3/4 + 红线文件 SHA-256 自动化脚本
│   │   └── run_micro_sim_v25.py           # V2.5 微测试自动化仿真脚本
│   └── vivado/                            # 轻量级 Vivado 2021.1 Tcl 重建脚本、约束与实测报告
│       ├── package_rtdetr_ip.tcl          # 封装 rtdetr_accel:3.0 自定义 IP-XACT
│       ├── build_system.tcl               # 一键生成 Block Design、综合、布局布线与比特流
│       ├── ps8_zu15eg_preset.tcl          # XCZU15EG PS8 硬件配置预设
│       ├── set_threads8.tcl               # 8 线程编译钩子
│       ├── rtdetr_v25.xdc                 # 匹配 BUFGCE_DIV CLOCK_DELAY_GROUP 实现约束
│       └── reports/                       # 实测布局布线报告（utilization / timing / clocks）
└── pynq/                                  # PYNQ-ZU15EG 板端部署驱动与实时演示
    ├── rtdetr_v3_isa.hpp                  # C++ 微指令与 CSR 头文件（与 rtdetr_v3_isa.svh 逐位同步）
    ├── rtdetr_ps_runtime.cpp              # ARM64 NEON+OpenMP 运行时、微指令编译器与 N=4 调度器
    ├── build_ps_lib.sh                    # 板端一键编译 lib_rtdetr_ps.so
    ├── pynq_rtdetr.py                     # PYNQ Overlay 驱动、4-Base CMA 管理与单帧/流水推理接口
    ├── demo_video_v3.py                   # 任意长度视频 N=4 实时流水推理与 HUD H.264 导出工具
    ├── rtdetr_pynq_demo.ipynb             # PYNQ Jupyter 交互式演示 Notebook
    └── test_pynq_mock.py                  # 无开发板离线端到端 Mock 与 Gate 1/2 回归测试
```

---

## 快速开始

### 1. 算法训练、2:4 稀疏化、W4A8 QAT 与定点导出（PC / GPU）

#### 环境准备

```bash
# 1. 安装 Python 依赖（请先根据本机 CUDA 版本安装 PyTorch）
pip install -r requirements.txt

# 2. 拉取上游 RT-DETRv2 模型定义（用于 PResNet / HybridEncoder / RTDETRTransformerv2 基础组件）
git clone https://github.com/lyuwenyu/RT-DETR.git third_party/RT-DETR
```

#### 数据准备与 4 阶段训练

下载 PASCAL VOC2007 数据集与官方预训练权重 `rtdetrv2_r18vd_dsp_3x_coco.pth`（放入 `checkpoints/`），运行：

```bash
# 0. VOC XML -> COCO JSON
python algorithm/prepare_voc_coco.py --voc-root /path/to/VOCdevkit/VOC2007 --out-dir data

# 可选：运行 GPU 全链路冒烟测试（验证 LFM、RepFold、BNFold、2:4 打包与 W4A8 整数前向）
python algorithm/test_smoke.py

# Stage 1: COCO-80 -> VOC-20 FP32 Teacher 基线
python algorithm/train_pipeline.py --stage baseline --voc-img-dir /path/to/VOC2007/JPEGImages --epochs 6

# Stage 2: 2D LFM 替代 AIFI + Top-100 优先剪枝
python algorithm/train_pipeline.py --stage lfm_hw --voc-img-dir /path/to/VOC2007/JPEGImages --epochs 3

# Stage 3: RepFold + 100% 严格 2:4 结构化稀疏
python algorithm/train_pipeline.py --stage sparse24 --voc-img-dir /path/to/VOC2007/JPEGImages --epochs 3

# Stage 4: Conv+BN 折叠 + W4A8/W8A8 QAT + Base-2 Softmax（可调大 --epochs 进一步提升精度）
python algorithm/train_pipeline.py --stage qat_w4a8 --voc-img-dir /path/to/VOC2007/JPEGImages --epochs 12

# 导出 V2.5/V3.0 组主序预分块权重与 DAG 元数据（输出 export_fpga/weights_hw_v2.bin & model_manifest_v2.json）
python algorithm/export_fpga_v2.py
```

---

### 2. RTL 仿真验证与 Vivado 2021.1 比特流重建（PC / Linux）

#### 运行 Vivado xsim Gate 3 / Gate 4 自动化验证

脚本会自动校核 5 个关键红线文件的 SHA-256 完整性，并运行 AXI4 协议压测（`tb_v3_axi_stress.sv`）和微指令链回放（`tb_v3_cmd_chain.sv`）：

```bash
# 指定 Vivado bin 目录（或提前设置环境变量 XILINX_VIVADO / VIVADO_BIN）
python hw/rtl/run_v3_xsim_gates.py --vivado-bin /path/to/Vivado/2021.1/bin --directed-only
```

#### 从纯 RTL 一键重建 XCZU15EG 比特流（无需手工建 Vivado 工程）

```bash
# Step 1: 封装 V3.0 自治加速器 IP (user.org:user:rtdetr_accel:3.0)
vivado -mode batch -source hw/vivado/package_rtdetr_ip.tcl

# Step 2: 自动创建 Block Design、综合、布局布线、URAM 写使能审计并导出 pynq/rtdetr_zu15eg.{bit,hwh}
vivado -mode batch -source hw/vivado/build_system.tcl
```

> 默认 `build_system.tcl` 中 `pp_phys = 4`（`B1-b` 档位，560 DSP）。如需更高并行度，可将其改为 `pp_phys = 8`（`C1-b` 档位，1,104 DSP / 31.3%）。

---

### 3. PYNQ-ZU15EG 板端部署与实时推理

从 **GitHub Releases** 下载（或由前两步自行生成）`rtdetr_zu15eg.bit`、`rtdetr_zu15eg.hwh`、`weights_hw_v2.bin`、`model_manifest_v2.json`，放入 `pynq/` 目录（参见 [`docs/RELEASE_ASSETS.md`](docs/RELEASE_ASSETS.md)）：

```bash
cd pynq

# 1. 编译 ARM64 NEON + OpenMP 运行时共享库 lib_rtdetr_ps.so
bash build_ps_lib.sh

# 2. 单图推理与 20 帧板端 Benchmark
sudo /usr/local/share/pynq-venv/bin/python3 pynq_rtdetr.py \
    --bit rtdetr_zu15eg.bit \
    --weights weights_hw_v2.bin \
    --manifest model_manifest_v2.json \
    --image test.jpg --out-img result.jpg --benchmark 20

# 3. 连续视频 N=4 异步流水实时推理并导出带 HUD 的 H.264 视频
sudo /usr/local/share/pynq-venv/bin/python3 demo_video_v3.py \
    --bit rtdetr_zu15eg.bit \
    --weights weights_hw_v2.bin \
    --manifest model_manifest_v2.json \
    --video input.mp4 --out-video output_hud.mp4
```

也可以在开发板 Jupyter 中直接打开 `pynq/rtdetr_pynq_demo.ipynb` 进行交互式演示；若暂无开发板，可在任意机器运行离线 Mock 测试：

```bash
python pynq/test_pynq_mock.py
```

---

## 深入文档

- [V3.0 `"RTD6"` 硬件微架构、ISA 与软硬协同设计规格书](docs/ARCHITECTURE.md)
- [GitHub Releases 二进制部署产物说明](docs/RELEASE_ASSETS.md)
- [Vivado 2021.1 Post-Route 资源与时序报告](hw/vivado/reports/utilization.rpt)

---

## 致谢与协议

- 上游检测器架构参考 [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)（RT-DETRv2-R18-DSP）。
- DSP48E2 级联与双频计算方法参考 Xilinx WP486 / UG579 与 PG338。
- 本项目源码采用 [MIT License](LICENSE) 开源。
