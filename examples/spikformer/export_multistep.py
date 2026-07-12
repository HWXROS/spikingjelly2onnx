#!/usr/bin/env python3
"""
Export multi-step trained Spikformer as single-step ONNX/MLIR for FHCA.

Strategy:
1. Train with multi-step model (T=4) -> save checkpoint
2. Load checkpoint into SINGLE-STEP model (avoids 5D tensor issues in FHCA)
3. spiking_mlir replaces LIF neurons with custom ops
4. ONNX graph contains single-frame computation (T=1)
5. Temporal loop (T=4) is handled by testbench calling control() 4 times
"""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../spiking_mlir_main'))

from spikformer_cifar10_singlestep import spikformer_cifar10
from spiking_mlir import import_onnx_model


def export_multistep(checkpoint_path, output_dir="./result"):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Exporting Multi-Step Spikformer (T=4 trained -> single-step ONNX)")
    print("=" * 60)

    # Load multi-step trained weights into single-step model for export
    print(f"Loading checkpoint: {checkpoint_path}")
    model = spikformer_cifar10()  # Single-step model (no T dimension)

    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=True)
        print("Checkpoint loaded into single-step model successfully.")
    else:
        print(f"WARNING: Checkpoint not found. Using random weights.")

    # Apply BN fusion (mandatory for FHCA)
    print("\nApplying BatchNorm fusion...")
    from fuse_bn import fuse_model
    model = fuse_model(model)
    model.eval()
    print(f"BN fusion done.")

    print(f"Model: {type(model).__name__}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Export mode: single-step (no T dimension in ONNX)")
    print(f"Training mode: T=4 multi-step")

    # Verify forward pass
    dummy = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(dummy)
    print(f"Forward test: input={dummy.shape} -> output={out.shape}")

    # Export ONNX + MLIR
    print("\n" + "=" * 60)
    print("Exporting ONNX + MLIR via spiking_mlir...")
    print("=" * 60)

    onnx_path = os.path.join(output_dir, "spikformer_cifar10_multistep.onnx")
    mlir_path = os.path.join(output_dir, "spikformer_cifar10_multistep.mlir")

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
    checkpoint = "./result/spikformer_cifar10_multistep_best.pth"
    export_multistep(checkpoint)
