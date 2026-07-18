# CogniSNN (DVS-Gesture, RGA 随机图 SNN)

- **模型来源**：[Yongsheng124/CogniSNN](https://github.com/Yongsheng124/CogniSNN)（arXiv:2505.05992，ECAI-2025），RGA 随机图架构 + ResNode（OR Gate）+ Tailored Pooling
- **权重来源**：自训练（DVS-Gesture，11 类手势；官方无预训练权重发布）
- **时间步**：T=5（论文配置 T=5/8/16）
- **数据集**：DVS128 Gesture（事件流，T 帧逐步输入，TB 用 per-step input 模式）
- **验证状态**：FHCA 编译全通；随机权重下 C-Sim 与 PyTorch bit-exact（HLS==PyT 2/2, L2=0）；训练进行中

## 目录

```
train/       train.py（CPU 适配版）/ smodel.py / graph.py / train_original.py（官方原版存档）
weights/     cognisnn_best.pth（训练产出，.gitignore）
export/      model.py（单步版：ParametricLIFNode + OR Gate + 图加权求和）
             export.py（BN 融合 + spiking_mlir 导出）
             gen_test_data.py（DVS 测试样本 + PyTorch T 步参考输出生成）
result/      导出产物（onnx/mlir）
```

## 结构要点（FHCA 适配）

- **单步化**：MultiStepParametricLIFNode → `neuron.ParametricLIFNode`，SeqToANNContainer 剥离，T 循环外置
- **OR Gate**：`out = 1 - (1-a)*(1-b)`，纯 element-wise 算术，ONNX Sub/Mul 直接支持
- **边加权**：`sigmoid(可训练权重)` 加权求和多路输入，hca-opt 可将 sigmoid lower 为 linalg 算术
- **Tailored Pooling**：静态 AvgPool2d（trace 时形状已固定）
- **图拓扑**：`RandomGraph(node_num=5, p=0.75, 'ER')`，seed=2020 复现官方拓扑

## 复现流程

```bash
# 1. 训练（CPU 慢，后台跑；每轮提升即保存 weights/cognisnn_best.pth）
python train/train.py --epochs 300 --T 5

# 2. 一键流水线（导出→FHCA→TB→测试数据→C-Sim）
python tools/run_pipeline.py --model cognisnn
```

## 注意

- 数据集 SpikingJelly 不能自动下载，需手动从 IBM box 下载到 `/home/hwx/HCA/datasets/DVS128Gesture/download/`（md5 校验已过）
- 官方代码在 main 分支被删除过，本目录代码提取自历史 commit 6af98ab
