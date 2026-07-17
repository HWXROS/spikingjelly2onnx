# Spikingformer (Official, CIFAR-10)

- **模型来源**：[TheBrainLab/Spikingformer](https://github.com/TheBrainLab/Spikingformer) CIFAR-10 官方模型（Spikingformer-4-384，4 blocks, embed_dim=384, num_heads=12）
- **权重来源**：官方 checkpoint `checkpoint-405.pth.tar`（T=4 准确率 95.81%），本地存放于 `weights/`（不入 git）
- **时间步**：T=4
- **验证状态**：FHCA v1.2 C-Sim T=4 × 5 图，Accuracy 5/5，与 PyTorch T=4 输出 bit-exact（Avg L2=0）

## 目录

```
train/       （无 — 官方权重，无需训练）
weights/     spikingformer_checkpoint-405.pth.tar（.gitignore，本地保留）
export/      导出与验证脚本
result/      导出产物（onnx/mlir）
```

## 复现流程

```bash
cd export/

# 1. 导出 ONNX + MLIR（restore BN -> 加载 checkpoint -> fuse BN -> spiking_mlir 导出）
python export.py

# 2. FHCA 编译（在 FastHCA/gen-mlir2hls/spikingformer_official/ 下执行，见 fhca-skill）

# 3. 生成 PyTorch T=4 参考输出（直接写入 vitis_ws 测试目录）
python gen_expected.py --t 4 \
  --images-dir ../../../../vitis_ws/vitis_ws_spikingformer_official/test_images

# 4. C-Sim（vitis_ws/vitis_ws_spikingformer_official/，TB 由 FHCA_main/tools/gen_vitis_tb.py 生成）
```
