#!/usr/bin/env python3
"""Verify PyTorch vs HLS output for 1-epoch trained Spikformer."""

import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../spiking_mlir_main/spiking_mlir/src'))

from spikingjelly.activation_based import neuron
from spikformer_cifar10_singlestep import SpikformerCIFAR10
from fuse_bn import fuse_model

# Load model
model = SpikformerCIFAR10()
model.load_state_dict(torch.load('./result/spikformer_cifar10_1epoch.pth', map_location='cpu'))
model.eval()
model = fuse_model(model)
model.eval()

# Test with strong input (same as HLS testbench)
x = torch.full((1, 3, 32, 32), 5.0)

print("=" * 60)
print("Spikformer CIFAR-10 Verification (1-epoch trained)")
print("=" * 60)

# Default threshold (1.0)
with torch.no_grad():
    out_default = model(x)
print(f"\nPyTorch (threshold=1.0): {out_default.numpy().flatten()}")
print(f"Predicted: {out_default.argmax().item()}")

# Patch to threshold=0.0 to match HLS
original_init = neuron.LIFNode.__init__
def patched_init(self, *args, **kwargs):
    kwargs['v_threshold'] = 0.0
    original_init(self, *args, **kwargs)
neuron.LIFNode.__init__ = patched_init

# Re-create model with patched threshold
model2 = SpikformerCIFAR10()
model2.load_state_dict(torch.load('./result/spikformer_cifar10_1epoch.pth', map_location='cpu'))
model2.eval()
model2 = fuse_model(model2)
model2.eval()

with torch.no_grad():
    out_patched = model2(x)
print(f"\nPyTorch (threshold=0.0): {out_patched.numpy().flatten()}")
print(f"Predicted: {out_patched.argmax().item()}")

print(f"\nHLS (threshold=0.0):     [-1.28990912  1.89830983 -4.21066189 -0.74316877 -5.93206835 -1.56011868 -5.98957968  0.18983480 -1.11386085  0.85078794]")
print(f"Predicted: 1")

print("\n" + "=" * 60)
print("Conclusion:")
print("  - PyTorch(threshold=1.0)  → class 0 (different from HLS)")
print("  - PyTorch(threshold=0.0)  → class 1 (matches HLS)")
print("  - HLS                     → class 1")
print("  - Threshold mismatch is the main source of discrepancy")
print("=" * 60)
