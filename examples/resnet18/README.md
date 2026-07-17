# ResNet18 (Spiking, ImageNet)

- **模型来源**：Spiking ResNet18（ImageNet，1000 类，3ch 224×224）
- **权重来源**：torchvision pretrained ResNet18 权重（在线下载，无需本地权重文件，无 `train/`）
- **时间步**：T=4
- **验证状态**：FHCA v1.2 C-Sim T=4 通过（vitis_ws/vitis_ws_resnet18_v12）

## 目录

```
weights/     README（权重来源说明，torchvision 自动下载）
export/      导出与权重提取脚本
result/      导出产物（onnx/mlir）
```

## 复现流程

```bash
cd export/

# 1. 导出 ONNX + MLIR（spiking_mlir，自动 BN 融合）
python export.py

# 2. 提取权重到 DDR 缓冲区格式
python extract_weights.py

# 3. FHCA 编译产物在 FastHCA/gen-mlir2hls/resnet18/output/
#    （注意：vitis_ws 使用的 hls_v12.cpp 在此基础上有手工 kernel3 transpose 修复，
#     修复尚未回馈到 codegen，见 fhca-skill 已知问题）
```

## 注意

FHCA 编译中间产物（final.mlir、gen/、hls*.cpp）已按规则归位到
`FastHCA/gen-mlir2hls/resnet18/output/`，本目录不保留副本。
