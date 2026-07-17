#!/usr/bin/env python3
"""
Export official Spikingformer (single-step, BN-fused) to ONNX/MLIR for FHCA.
"""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../spiking_mlir_main'))

from model import spikingformer_official_singlestep
from fuse_bn import restore_bn_modules, fuse_model
from spiking_mlir import import_onnx_model


def export_official(checkpoint_path, output_dir="./result"):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Exporting Official Spikingformer (single-step, BN-fused)")
    print("=" * 60)

    # Create model with BN placeholders, then restore real BN modules
    model = spikingformer_official_singlestep()
    model = restore_bn_modules(model)

    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        state = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        print(f"Checkpoint loaded: {checkpoint_path}  |  Metric: {ckpt.get('metric', 'N/A')}")
    else:
        print(f"WARNING: Checkpoint not found. Using random weights.")

    print("\nBN fusion...")
    model = fuse_model(model)
    model.eval()

    print(f"Model: {type(model).__name__}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Save fused state dict
    fused_path = os.path.join(output_dir, "spikingformer_official_fused.pth")
    torch.save(model.state_dict(), fused_path)
    print(f"Fused weights saved: {fused_path}")

    # Verify forward pass with LIF reset
    from spikingjelly.activation_based import functional
    dummy = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        functional.reset_net(model)
        out = model(dummy)
    print(f"Forward test: input={dummy.shape} -> output={out.shape}")

    # Export ONNX + MLIR
    print("\n" + "=" * 60)
    print("Exporting ONNX + MLIR via spiking_mlir...")
    print("=" * 60)

    onnx_path = os.path.join(output_dir, "spikingformer_official.onnx")
    mlir_path = os.path.join(output_dir, "spikingformer_official.mlir")

    try:
        import_onnx_model(
            model=model,
            input_shape=(1, 3, 32, 32),
            output_path=onnx_path,
            mlir_output_path=mlir_path,
            core_layer=None
        )
        print(f"\nExport successful!")
        print(f"  ONNX: {onnx_path}")
        print(f"  MLIR: {mlir_path}")
        return True
    except Exception as e:
        print(f"\nExport failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    checkpoint = os.path.join(os.path.dirname(__file__), "../weights/spikingformer_checkpoint-405.pth.tar")
    export_official(checkpoint)
