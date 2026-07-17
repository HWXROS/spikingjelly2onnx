# 权重来源

ResNet18 使用 torchvision 官方 pretrained 权重（`torchvision.models.resnet18(weights=...)`），
运行时自动下载到 `~/.cache/torch/hub/checkpoints/`，本目录无需存放权重文件。

模型为 ImageNet 1000 类，非自训练，因此无 `train/` 目录。
