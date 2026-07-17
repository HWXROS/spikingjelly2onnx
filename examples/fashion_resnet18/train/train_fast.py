#!/usr/bin/env python3
"""
Fast training: Standard ResNet18 on Fashion-MNIST (96x96).
Weights are then transferred to Spiking ResNet18 for ONNX export.
"""

import os
os.environ['OMP_NUM_THREADS'] = '64'
os.environ['MKL_NUM_THREADS'] = '64'

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

BATCH_SIZE = 256
EPOCHS = 3
LR = 1e-3
DEVICE = torch.device('cpu')
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../weights')
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../result')
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

torch.set_num_threads(64)

print(f"Device: {DEVICE}")
print(f"PyTorch threads: {torch.get_num_threads()}")

transform = transforms.Compose([
    transforms.Resize(96),
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=16, persistent_workers=True, prefetch_factor=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=16, persistent_workers=True, prefetch_factor=2)

# Standard ResNet18 (much faster on CPU)
model = torchvision.models.resnet18(weights=None)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.fc = nn.Linear(512, 10)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print("\n" + "="*60)
print("Training Standard ResNet18 on Fashion-MNIST (96x96)")
print("="*60)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out = model(images)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        if batch_idx % 20 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}  Batch {batch_idx}/{len(train_loader)}  "
                  f"Loss: {loss.item():.4f}  Acc: {100.*correct/total:.2f}%", flush=True)
    print(f"Epoch {epoch+1} done. Train Acc: {100.*correct/total:.2f}%")

# Evaluation
print("\nEvaluating on test set...")
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        out = model(images)
        pred = out.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
print(f"Test Accuracy: {100.*correct/total:.2f}%")

# Save checkpoint
checkpoint = {'model_state_dict': model.state_dict(), 'test_acc': 100.*correct/total}
torch.save(checkpoint, os.path.join(WEIGHTS_DIR, 'fashion_resnet18_fast.pth'))

# Generate test samples
import numpy as np
test_samples = []
test_labels = []
for i in range(8):
    img, label = test_dataset[i]
    test_samples.append(img.numpy())
    test_labels.append(label)

for idx, (img, label) in enumerate(zip(test_samples, test_labels)):
    fname = os.path.join(RESULT_DIR, f'test_image_{idx}_label{label}.bin')
    img.astype(np.float32).tofile(fname)

with open(os.path.join(RESULT_DIR, 'test_labels.txt'), 'w') as f:
    for idx, label in enumerate(test_labels):
        f.write(f"test_image_{idx}_label{label}.bin {label}\n")
print(f"Ground truth: {test_labels}")

# Transfer weights to Spiking ResNet18 and export ONNX
print("\nTransferring weights to Spiking ResNet18 and exporting ONNX...")
from spikingjelly.activation_based.model import spiking_resnet
from spikingjelly.activation_based import neuron, surrogate, functional

snn_model = spiking_resnet.spiking_resnet18(
    pretrained=False,
    spiking_neuron=neuron.IFNode,
    surrogate_function=surrogate.ATan(),
    detach_reset=True
)
snn_model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
snn_model.fc = nn.Linear(512, 10)
functional.set_step_mode(snn_model, step_mode='s')

# Load weights from standard ResNet18
snn_model.load_state_dict(model.state_dict(), strict=False)
snn_model.eval()

# Export ONNX using spiking_mlir
from spiking_mlir import import_onnx_model
import_onnx_model(
    model=snn_model,
    input_shape=(1, 1, 96, 96),
    output_path=os.path.join(RESULT_DIR, 'fashion_resnet18_hca.onnx'),
    mlir_output_path=os.path.join(RESULT_DIR, 'fashion_resnet18.mlir'),
    core_layer=None
)
print(f"ONNX: {RESULT_DIR}/fashion_resnet18_hca.onnx")
print(f"MLIR: {RESULT_DIR}/fashion_resnet18.mlir")
print("\nDone.")
