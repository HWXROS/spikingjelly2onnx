#!/usr/bin/env python3
"""
Train Spikformer CIFAR-10 for multiple epochs on CPU.
Loads 1-epoch checkpoint and continues training.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from spikingjelly.activation_based import neuron, functional
from spikformer_cifar10_singlestep import SpikformerCIFAR10
import time
import os

BATCH_SIZE = 64
LR = 5e-4
WEIGHT_DECAY = 0.05
EPOCHS = 10
DEVICE = torch.device('cpu')

def main():
    print("=" * 60)
    print(f"Spikformer CIFAR-10 Training (CPU, {EPOCHS} epochs)")
    print("=" * 60)
    
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=False)
    testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=False)
    
    model = SpikformerCIFAR10(
        img_size_h=32, img_size_w=32, patch_size=4,
        embed_dims=384, num_heads=12, mlp_ratio=4,
        in_channels=3, num_classes=10
    )
    model.to(DEVICE)
    
    # Load 1-epoch checkpoint
    checkpoint_path = './result/spikformer_cifar10_1epoch.pth'
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Cosine annealing over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(trainloader) * EPOCHS)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{EPOCHS} ---")
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()
        
        for batch_idx, (images, labels) in enumerate(trainloader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            functional.reset_net(model)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
                elapsed = time.time() - start_time
                print(f"  [{batch_idx+1}/{len(trainloader)}] Loss: {loss.item():.4f} "
                      f"Acc: {100.*correct/total:.2f}% | Elapsed: {elapsed:.0f}s")
        
        train_time = time.time() - start_time
        train_acc = 100. * correct / total
        print(f"Train: loss={total_loss/len(trainloader):.4f} acc={train_acc:.2f}% time={train_time:.0f}s")
        
        # Test
        model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0.0
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
                functional.reset_net(model)
        
        test_acc = 100. * test_correct / test_total
        print(f"Test:  loss={test_loss/len(testloader):.4f} acc={test_acc:.2f}%")
        
        # Save best
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = './result/spikformer_cifar10_best.pth'
            torch.save(model.state_dict(), save_path)
            print(f"*** New best! Saved to {save_path} (acc={best_acc:.2f}%)")
        
        # Save latest
        torch.save(model.state_dict(), './result/spikformer_cifar10_latest.pth')
    
    print(f"\n{'='*60}")
    print(f"Training complete! Best test acc: {best_acc:.2f}%")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
