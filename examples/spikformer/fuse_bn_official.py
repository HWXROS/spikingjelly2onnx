#!/usr/bin/env python3
"""
Fuse BN into preceding Conv2d/Conv1d for official Spikingformer.
Handles:
  - Conv2d + BatchNorm2d (Tokenizer, MLP)
  - Conv1d + BatchNorm1d (Attention Q/K/V/Proj)
"""

import os
import torch
import torch.nn as nn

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

def fuse_conv1d_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d):
    assert conv.out_channels == bn.num_features
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight if bn.weight is not None else torch.ones_like(bn.running_mean)
    beta = bn.bias if bn.bias is not None else torch.zeros_like(bn.running_mean)
    eps = bn.eps
    std = torch.sqrt(var + eps)
    scale = gamma / std
    fused_weight = conv.weight * scale.view(-1, 1, 1)
    if conv.bias is not None:
        fused_bias = (conv.bias - mean) * scale + beta
    else:
        fused_bias = beta - mean * scale
    fused = nn.Conv1d(conv.in_channels, conv.out_channels, conv.kernel_size,
                      stride=conv.stride, padding=conv.padding,
                      dilation=conv.dilation, groups=conv.groups, bias=True)
    fused.weight.data = fused_weight
    fused.bias.data = fused_bias
    return fused

def restore_bn_modules(model: nn.Module):
    """Replace nn.Identity placeholders with real BatchNorm modules so the
    official checkpoint (which contains BN parameters) can be loaded."""
    pe = model.patch_embed
    pe.block0_bn = nn.BatchNorm2d(pe.block0_conv.out_channels)
    pe.block1_bn = nn.BatchNorm2d(pe.block1_conv.out_channels)
    pe.block2_bn = nn.BatchNorm2d(pe.block2_conv.out_channels)
    pe.block3_bn = nn.BatchNorm2d(pe.block3_conv.out_channels)
    pe.block4_bn = nn.BatchNorm2d(pe.block4_conv.out_channels)

    for block in model.block:
        attn = block.attn
        attn.q_bn = nn.BatchNorm1d(attn.q_conv.out_channels)
        attn.k_bn = nn.BatchNorm1d(attn.k_conv.out_channels)
        attn.v_bn = nn.BatchNorm1d(attn.v_conv.out_channels)
        attn.proj_bn = nn.BatchNorm1d(attn.proj_conv.out_channels)

        mlp = block.mlp
        mlp.mlp1_bn = nn.BatchNorm2d(mlp.mlp1_conv.out_channels)
        mlp.mlp2_bn = nn.BatchNorm2d(mlp.mlp2_conv.out_channels)

    return model


def fuse_model(model: nn.Module):
    """Fuse all Conv+BN pairs in official Spikingformer."""
    pe = model.patch_embed
    # Tokenizer Conv2d + BN2d
    pe.block0_conv = fuse_conv2d_bn(pe.block0_conv, pe.block0_bn)
    pe.block1_conv = fuse_conv2d_bn(pe.block1_conv, pe.block1_bn)
    pe.block2_conv = fuse_conv2d_bn(pe.block2_conv, pe.block2_bn)
    pe.block3_conv = fuse_conv2d_bn(pe.block3_conv, pe.block3_bn)
    pe.block4_conv = fuse_conv2d_bn(pe.block4_conv, pe.block4_bn)
    # Replace BN with Identity
    pe.block0_bn = nn.Identity()
    pe.block1_bn = nn.Identity()
    pe.block2_bn = nn.Identity()
    pe.block3_bn = nn.Identity()
    pe.block4_bn = nn.Identity()

    # Transformer blocks
    for block in model.block:
        attn = block.attn
        # Attention: Conv1d + BN1d
        attn.q_conv = fuse_conv1d_bn(attn.q_conv, attn.q_bn)
        attn.k_conv = fuse_conv1d_bn(attn.k_conv, attn.k_bn)
        attn.v_conv = fuse_conv1d_bn(attn.v_conv, attn.v_bn)
        attn.proj_conv = fuse_conv1d_bn(attn.proj_conv, attn.proj_bn)
        # Replace BN with Identity
        attn.q_bn = nn.Identity()
        attn.k_bn = nn.Identity()
        attn.v_bn = nn.Identity()
        attn.proj_bn = nn.Identity()

        mlp = block.mlp
        # MLP: Conv2d 1x1 + BN2d
        mlp.mlp1_conv = fuse_conv2d_bn(mlp.mlp1_conv, mlp.mlp1_bn)
        mlp.mlp2_conv = fuse_conv2d_bn(mlp.mlp2_conv, mlp.mlp2_bn)
        # Replace BN with Identity
        mlp.mlp1_bn = nn.Identity()
        mlp.mlp2_bn = nn.Identity()

    return model


def main():
    import sys
    sys.path.insert(0, '.')
    from spikingformer_official_singlestep import spikingformer_official_singlestep

    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else '/home/hwx/Downloads/checkpoint-405.pth.tar'
    out_path = sys.argv[2] if len(sys.argv) > 2 else './result/spikingformer_official_fused.pth'

    model = spikingformer_official_singlestep()
    print("Restoring real BatchNorm modules from Identity placeholders...")
    model = restore_bn_modules(model)

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"Missing keys: {missing}")
    if unexpected:
        print(f"Unexpected keys: {unexpected}")
    model.eval()

    from spikingjelly.activation_based import functional
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        functional.reset_net(model)
        out_orig = model(x).clone()

    print("Fusing BatchNorm layers...")
    model = fuse_model(model)

    with torch.no_grad():
        functional.reset_net(model)
        out_fused = model(x)

    diff = torch.abs(out_orig - out_fused).max().item()
    print(f"Max diff after fusion: {diff:.2e}")
    assert diff < 1e-4, f"Fusion error too large: {diff}"
    print("BN fusion verified OK!")

    # Save fused model
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"Saved fused weights: {out_path}")


if __name__ == "__main__":
    main()
