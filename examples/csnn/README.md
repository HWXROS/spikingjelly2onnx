# CSNN (Conv-SNN, legacy)

- **模型来源**：卷积 SNN（Conv2d + FC），MNIST
- **权重来源**：自训练（`train/train.py`，MNIST 数据集自动下载到 `data/`）
- **验证状态**：legacy（FHCA v1.0 时代验证过，未迁移到 v1.2；vitis_ws_CSNN 保留原样）

## 目录

```
train/       train.py（--data-path ./data --weights-path ./weights）
weights/     best_model.pth（训练产出，.gitignore；当前缺失，需重新训练）
export/      export.py（ONNX/MLIR 导出）/ gen_test_data.py（测试图片生成）
result/      测试图片 bin
data/        MNIST 数据集缓存（.gitignore，首次训练时自动创建）
```
