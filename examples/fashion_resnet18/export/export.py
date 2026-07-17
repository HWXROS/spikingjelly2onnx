#!/usr/bin/env python3
"""
Export Fashion-MNIST ResNet18 using spiking_mlir (like CSNN does).
This should preserve weights correctly since spiking_mlir handles
the custom op registration and layer replacement properly.
"""

import torch
import torch.nn as nn
import sys
import os

# Add spiking_mlir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../spiking_mlir_main/spiking_mlir/src'))

from spikingjelly.activation_based.model import spiking_resnet
from spikingjelly.activation_based import neuron, surrogate, functional
from spiking_mlir import import_onnx_model

# Config
T_STEPS = 4
DEVICE = torch.device('cpu')
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../weights')
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../result')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("Loading Spiking ResNet18...")
print("=" * 60)

# Build model
model = spiking_resnet.spiking_resnet18(
    pretrained=False,
    spiking_neuron=neuron.IFNode,
    surrogate_function=surrogate.ATan(),
    detach_reset=True
)

# Adapt for Fashion-MNIST
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.fc = nn.Linear(512, 10)

# Load trained weights (use finetuned checkpoint with best accuracy)
checkpoint = torch.load(os.path.join(WEIGHTS_DIR, 'fashion_resnet18_fast.pth'), map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])

model = model.to(DEVICE)
model.eval()

print(f"Model loaded: {type(model).__name__}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Verify PyTorch accuracy first
from torchvision import datasets, transforms
transform = transforms.Compose([
    transforms.Resize(96),
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

print("\nVerifying PyTorch accuracy on 8 test samples...")
functional.set_step_mode(model, step_mode='s')
correct = 0
for i in range(8):
    img, label = test_dataset[i]
    img = img.unsqueeze(0).to(DEVICE)
    functional.reset_net(model)
    out_seq = []
    for t in range(T_STEPS):
        out = model(img)
        out_seq.append(out)
    out_fr = torch.stack(out_seq).mean(0)
    pred = out_fr.argmax(dim=1).item()
    status = "✓" if pred == label else "✗"
    print(f"  Image {i}: pred={pred}, label={label} {status}")
    if pred == label:
        correct += 1
print(f"PyTorch accuracy: {correct}/8")

# Export using spiking_mlir
print("\n" + "=" * 60)
print("Exporting ONNX via spiking_mlir...")
print("=" * 60)

onnx_path = os.path.join(OUTPUT_DIR, 'fashion_resnet18_spikingmlir.onnx')
mlir_path = os.path.join(OUTPUT_DIR, 'fashion_resnet18_spikingmlir.mlir')

try:
    import_onnx_model(
        model=model,
        input_shape=(1, 1, 96, 96),
        output_path=onnx_path,
        mlir_output_path=mlir_path,
        core_layer=None
    )
    print(f"\n✅ Export successful!")
    print(f"ONNX: {onnx_path}")
    print(f"MLIR: {mlir_path}")
    
    # Verify ONNX weights
    print("\n" + "=" * 60)
    print("Verifying ONNX weights...")
    print("=" * 60)
    import onnx
    import numpy as np
    
    onnx_model = onnx.load(onnx_path)
    
    # Get PyTorch conv1 weight
    pt_w = model.conv1.weight.detach().numpy()
    bn_w = model.bn1.weight.detach().numpy()
    bn_rv = model.bn1.running_var.detach().numpy()
    eps = 1e-5
    scale = bn_w / np.sqrt(bn_rv + eps)
    expected_fused = pt_w * scale.reshape(-1, 1, 1, 1)
    
    # Get ONNX conv1 weight
    for init in onnx_model.graph.initializer:
        if 'Conv_193' in init.name or ('conv1' in init.name.lower() and 'weight' in init.name.lower()):
            onnx_w = np.frombuffer(init.raw_data, dtype=np.float32).reshape(list(init.dims))
            print(f"PyTorch conv1.weight first val: {pt_w.flat[0]:.6f}")
            print(f"Expected fused first val: {expected_fused.flat[0]:.6f}")
            print(f"ONNX conv1 first val: {onnx_w.flat[0]:.6f}")
            print(f"Expected / ONNX ratio: {expected_fused.flat[0] / onnx_w.flat[0]:.4f}")
            if np.allclose(expected_fused, onnx_w, rtol=0.01):
                print("✅ ONNX weights MATCH expected fused values!")
            else:
                print("❌ ONNX weights DO NOT MATCH!")
                diff = np.abs(expected_fused - onnx_w)
                print(f"   Max diff: {diff.max():.6f}")
            break
    else:
        print("Could not find conv1 weight in ONNX")
        for init in onnx_model.graph.initializer:
            print(f"  {init.name}: {init.dims}")
    
except Exception as e:
    print(f"\n❌ Export failed: {e}")
    import traceback
    traceback.print_exc()
