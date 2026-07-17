#!/usr/bin/env python3
"""
Train Spiking ResNet18 on Fashion-MNIST.
Adapt first conv (3->1 channel) and last fc (1000->10 classes).
Input resized to 224x224 to fit ResNet18 architecture.
"""

import os
os.environ['OMP_NUM_THREADS'] = '64'
os.environ['MKL_NUM_THREADS'] = '64'

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from spikingjelly.activation_based.model import spiking_resnet
from spikingjelly.activation_based import neuron, surrogate, functional

# Use all 64 cores
torch.set_num_threads(64)

# Config
T_STEPS = 4
BATCH_SIZE = 256
EPOCHS = 3
LR = 1e-3
DEVICE = torch.device('cpu')
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../weights')
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../result')
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

print(f"Device: {DEVICE}")
print(f"T_STEPS: {T_STEPS}")
print(f"PyTorch threads: {torch.get_num_threads()}")

# Data transforms: Fashion-MNIST is 28x28 grayscale, resize to 224x224
transform = transforms.Compose([
    transforms.Resize(96),
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))  # Fashion-MNIST mean/std
])

# Download Fashion-MNIST
train_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

# Use full dataset
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=16, persistent_workers=True, prefetch_factor=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=16, persistent_workers=True, prefetch_factor=2)

# Build model
model = spiking_resnet.spiking_resnet18(
    pretrained=False,
    spiking_neuron=neuron.IFNode,
    surrogate_function=surrogate.ATan(),
    detach_reset=True
)

# Adapt for Fashion-MNIST:
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.fc = nn.Linear(512, 10)

model = model.to(DEVICE)
functional.set_step_mode(model, step_mode='s')

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Training
print("\n" + "="*60)
print("Training Spiking ResNet18 on Fashion-MNIST")
print("="*60)

model.train()
total_loss = 0
correct = 0
total = 0

for batch_idx, (images, labels) in enumerate(train_loader):
    images = images.to(DEVICE, non_blocking=True)
    labels = labels.to(DEVICE, non_blocking=True)

    optimizer.zero_grad()
    functional.reset_net(model)

    # Manual T-step loop
    out_seq = []
    for t in range(T_STEPS):
        out = model(images)
        out_seq.append(out)
    out_seq = torch.stack(out_seq)
    out_fr = out_seq.mean(0)

    loss = criterion(out_fr, labels)
    loss.backward()
    optimizer.step()

    total_loss += loss.item()
    pred = out_fr.argmax(dim=1)
    correct += (pred == labels).sum().item()
    total += labels.size(0)

    if batch_idx % 5 == 0:
        print(f"Batch {batch_idx}/{len(train_loader)}  Loss: {loss.item():.4f}  Acc: {100.*correct/total:.2f}%", flush=True)

print(f"Train Acc: {100.*correct/total:.2f}%")

# Evaluation
print("\nEvaluating on test set...")
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        functional.reset_net(model)
        out_seq = []
        for t in range(T_STEPS):
            out = model(images)
            out_seq.append(out)
        out_seq = torch.stack(out_seq)
        out_fr = out_seq.mean(0)
        pred = out_fr.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

print(f"Test Accuracy: {100.*correct/total:.2f}%")

# Save checkpoint
checkpoint_path = os.path.join(WEIGHTS_DIR, 'fashion_resnet18.pth')
torch.save({
    'model_state_dict': model.state_dict(),
    'T_STEPS': T_STEPS,
    'test_acc': 100.*correct/total,
}, checkpoint_path)
print(f"Checkpoint saved to {checkpoint_path}")

# Generate test samples for HLS C-Sim
print("\nGenerating test samples...")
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
    print(f"  Saved {fname}")

with open(os.path.join(RESULT_DIR, 'test_labels.txt'), 'w') as f:
    for idx, label in enumerate(test_labels):
        f.write(f"test_image_{idx}_label{label}.bin {label}\n")
print(f"Ground truth labels: {test_labels}")

# Export ONNX
print("\nExporting ONNX...")
model.eval()
functional.reset_net(model)
dummy_input = torch.randn(1, 1, 96, 96).to(DEVICE)

onnx_path = os.path.join(RESULT_DIR, 'fashion_resnet18.onnx')
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    input_names=['input'],
    output_names=['output'],
    opset_version=11,
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)
print(f"ONNX exported to {onnx_path}")

print("\nDone.")
