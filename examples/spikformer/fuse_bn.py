#!/usr/bin/env python3
"""
Fuse BN into preceding Linear/Conv2d to avoid FHCA BatchNorm lowering bug.
"""

import torch
import torch.nn as nn
from spikformer_cifar10_singlestep import SpikformerCIFAR10

def fuse_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d):
    assert linear.out_features == bn.num_features
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight if bn.weight is not None else torch.ones_like(bn.running_mean)
    beta = bn.bias if bn.bias is not None else torch.zeros_like(bn.running_mean)
    eps = bn.eps
    
    std = torch.sqrt(var + eps)
    scale = gamma / std
    
    fused_weight = linear.weight * scale.unsqueeze(1)
    fused_bias = (linear.bias - mean) * scale + beta if linear.bias is not None else beta - mean * scale
    
    fused = nn.Linear(linear.in_features, linear.out_features, bias=True)
    fused.weight.data = fused_weight
    fused.bias.data = fused_bias
    return fused

def fuse_conv2d_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    assert conv.out_channels == bn.num_features
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight if bn.weight is not None else torch.ones_like(bn.running_mean)
    beta = bn.bias if bn.bias is not None else torch.zeros_like(bn.running_mean)
    eps = bn.eps
    
    std = torch.sqrt(var + eps)
    scale = gamma / std
    
    fused_weight = conv.weight * scale.view(-1, 1, 1, 1)
    
    if conv.bias is not None:
        fused_bias = (conv.bias - mean) * scale + beta
    else:
        fused_bias = beta - mean * scale
    
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                      stride=conv.stride, padding=conv.padding, 
                      dilation=conv.dilation, groups=conv.groups, bias=True)
    fused.weight.data = fused_weight
    fused.bias.data = fused_bias
    return fused

def fuse_model(model: nn.Module):
    """Fuse all Linear+BN1d and Conv2d+BN2d pairs."""
    pe = model.patch_embed
    pe.proj_conv = fuse_conv2d_bn(pe.proj_conv, pe.proj_bn)
    pe.proj_conv1 = fuse_conv2d_bn(pe.proj_conv1, pe.proj_bn1)
    pe.proj_conv2 = fuse_conv2d_bn(pe.proj_conv2, pe.proj_bn2)
    pe.proj_conv3 = fuse_conv2d_bn(pe.proj_conv3, pe.proj_bn3)
    pe.rpe_conv = fuse_conv2d_bn(pe.rpe_conv, pe.rpe_bn)
    
    # Remove BN layers (replace with Identity)
    pe.proj_bn = nn.Identity()
    pe.proj_bn1 = nn.Identity()
    pe.proj_bn2 = nn.Identity()
    pe.proj_bn3 = nn.Identity()
    pe.rpe_bn = nn.Identity()
    
    # Blocks
    for block in model.block:
        block.attn.q_linear = fuse_linear_bn(block.attn.q_linear, block.attn.q_bn)
        block.attn.k_linear = fuse_linear_bn(block.attn.k_linear, block.attn.k_bn)
        block.attn.v_linear = fuse_linear_bn(block.attn.v_linear, block.attn.v_bn)
        block.attn.proj_linear = fuse_linear_bn(block.attn.proj_linear, block.attn.proj_bn)
        
        block.mlp.fc1_linear = fuse_linear_bn(block.mlp.fc1_linear, block.mlp.fc1_bn)
        block.mlp.fc2_linear = fuse_linear_bn(block.mlp.fc2_linear, block.mlp.fc2_bn)
        
        # Replace BN with Identity
        block.attn.q_bn = nn.Identity()
        block.attn.k_bn = nn.Identity()
        block.attn.v_bn = nn.Identity()
        block.attn.proj_bn = nn.Identity()
        block.mlp.fc1_bn = nn.Identity()
        block.mlp.fc2_bn = nn.Identity()
    
    return model

def main():
    model = SpikformerCIFAR10()
    model.load_state_dict(torch.load('./result/spikformer_cifar10_trained.pth', map_location='cpu'))
    model.eval()
    
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out_orig = model(x).clone()
    
    print("Fusing BatchNorm layers...")
    model = fuse_model(model)
    model.eval()
    
    with torch.no_grad():
        out_fused = model(x)
    
    diff = (out_orig - out_fused).abs().max().item()
    print(f"Max diff after fusion: {diff:.6f}")
    
    # Save full model
    torch.save(model, './result/spikformer_cifar10_fused.pth')
    print("Saved fused model")

if __name__ == "__main__":
    main()
