# 二进制发布产物说明（GitHub Releases）

为保持 Git 仓库轻量与版本历史干净，本仓库仅托管纯源码（SystemVerilog/Verilog RTL、PyTorch 训练/量化/导出代码、PYNQ ARM64 C++/Python 运行时及 Vivado Tcl 重建脚本）。以下体积较大的二进制部署与验证文件建议通过 **GitHub Releases** 发布，或在本地按文档一键重新生成：

| 文件名 | 大小 | 用途 | 放置路径 | 生成方式 |
| :--- | :---: | :--- | :--- | :--- |
| `rtdetr_zu15eg.bit` | ~28.0 MB | XCZU15EG V3.0（`"RTD6"`）560-DSP 250/500 MHz 比特流 | `pynq/rtdetr_zu15eg.bit` | `vivado -mode batch -source hw/vivado/build_system.tcl` |
| `rtdetr_zu15eg.hwh` | ~230 KB | 对应比特流的 Vivado 硬件交接文件（PYNQ Overlay 必需） | `pynq/rtdetr_zu15eg.hwh` | 同上，随 `.bit` 自动导出 |
| `weights_hw_v2.bin` | ~8.06 MB | V2.5/V3.0 组主序预分块 2:4 W4A8/W8A8 定点权重包 | `export_fpga/weights_hw_v2.bin`（或 `pynq/`） | `python algorithm/export_fpga_v2.py` |
| `model_manifest_v2.json` | ~371 KB | 114 层硬件拓扑 DAG、折叠尺度与融合元数据 | `export_fpga/model_manifest_v2.json`（或 `pynq/`） | 同上，随 `weights_hw_v2.bin` 自动导出 |
| `stage4_qat_w4a8_24.pth` *(可选)* | ~154 MB | Stage 4 W4A8 + 2:4 稀疏 QAT PyTorch 权重 | `checkpoints/stage4_qat_w4a8_24.pth` | `python algorithm/train_pipeline.py --stage qat_w4a8` |

## 板端部署最小文件集

如果直接在 **PYNQ-ZU15EG** 开发板上运行实片推理，只需将上述前 4 个文件放到 `pynq/` 目录下，再执行：

```bash
cd pynq
bash build_ps_lib.sh
sudo /usr/local/share/pynq-venv/bin/python3 pynq_rtdetr.py \
    --bit rtdetr_zu15eg.bit \
    --weights weights_hw_v2.bin \
    --manifest model_manifest_v2.json \
    --image test.jpg --out-img result.jpg --benchmark 20
```
