# Fashion-ResNet18 (Spiking, Fashion-MNIST)

- **模型来源**：Spiking ResNet18 适配 Fashion-MNIST（10 类，1ch 96×96）
- **权重来源**：自训练（替代梯度 ATan，IFNode）
- **时间步**：T=4
- **验证状态**：FHCA v1.2 C-Sim T=4 通过（vitis_ws/vitis_ws_fashion_resnet18_v12）

## 目录

```
train/       train_fast.py（推荐，3 epochs CPU 快速训练）/ train.py（完整训练）
weights/     fashion_resnet18_fast.pth / fashion_resnet18.pth（.gitignore，本地保留）
export/      export.py（ONNX/MLIR 导出）/ extract_weights.py（DDR 权重提取）
result/      导出产物（onnx/mlir/测试图片 bin）
data/        Fashion-MNIST 数据集缓存（.gitignore）
```

## 复现流程

```bash
# 1. 训练（产出 weights/fashion_resnet18_fast.pth + result/onnx+mlir）
python train/train_fast.py

# 2. 或仅重新导出（从 weights/ 加载，不重新训练）
python export/export.py

# 3. 提取权重到 DDR 缓冲区格式（供 vitis_ws 使用）
python export/extract_weights.py

# 4. FHCA 编译产物在 FastHCA/gen-mlir2hls/fashion_resnet18_spikingmlir/output/
```

## 注意

- FHCA 编译中间产物（final.mlir、gen/、hls.cpp）已归位
  `FastHCA/gen-mlir2hls/fashion_resnet18_spikingmlir/output/`，本目录不保留副本。
- 多图测试数据（8 张带标签图片 + PyTorch T=1/T=4 参考输出）已迁移到
  `vitis_ws/vitis_ws_fashion_resnet18_v12/test_images/`。
