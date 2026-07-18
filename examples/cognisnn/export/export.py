#!/usr/bin/env python3
"""
导出 CogniSNN（单步，BN 融合）→ ONNX + MLIR，供 FHCA 编译。
用法: python export.py [--checkpoint ../weights/cognisnn_best.pth]
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../spiking_mlir_main'))

from model import cognisnn_dvsgesture_singlestep
from spiking_mlir import import_onnx_model, auto_fuse_bn
from spikingjelly.activation_based import functional

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, '../weights/cognisnn_best.pth')
RESULT_DIR = os.path.join(HERE, '../result')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=DEFAULT_CKPT)
    args = ap.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)

    print("=" * 60)
    print("Exporting CogniSNN (single-step, BN-fused)")
    print("=" * 60)

    model = cognisnn_dvsgesture_singlestep()

    if os.path.exists(args.checkpoint):
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Checkpoint loaded: {args.checkpoint}")
        if missing:
            print(f"  missing keys: {len(missing)} (e.g. {missing[:3]})")
        if unexpected:
            print(f"  unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})")
    else:
        print(f"WARNING: {args.checkpoint} 不存在，使用随机初始化权重（仅验证工具链）")

    print("\nBN fusion (auto_fuse_bn)...")
    model = auto_fuse_bn(model, inplace=False, verbose=True)
    model.eval()

    # 验证前向
    dummy = torch.randn(1, 2, 128, 128)
    with torch.no_grad():
        functional.reset_net(model)
        out = model(dummy)
    print(f"Forward test: {tuple(dummy.shape)} -> {tuple(out.shape)}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    onnx_path = os.path.join(RESULT_DIR, 'cognisnn.onnx')
    mlir_path = os.path.join(RESULT_DIR, 'cognisnn.mlir')

    print("\nExporting ONNX + MLIR via spiking_mlir...")
    import_onnx_model(
        model=model,
        input_shape=(1, 2, 128, 128),
        output_path=onnx_path,
        mlir_output_path=mlir_path,
        core_layer=None,
    )
    print(f"  ONNX: {onnx_path}")
    print(f"  MLIR: {mlir_path}")


if __name__ == '__main__':
    main()
