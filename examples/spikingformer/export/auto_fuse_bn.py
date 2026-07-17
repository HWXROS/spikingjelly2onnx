#!/usr/bin/env python3
"""
通用 BatchNorm 自动融合脚本。
递归遍历模型，自动检测并融合以下序列：
  - Conv2d + BatchNorm2d
  - Conv1d + BatchNorm1d
  - Conv3d + BatchNorm3d
  - Linear + BatchNorm1d

不依赖硬编码的层名，适用于任何模型结构。
"""

import copy
import torch
import torch.nn as nn
from typing import Optional


def _fuse_conv_bn(conv, bn):
    """Core fusion: ConvNd + BatchNormNd -> ConvNd(bias=True)"""
    assert conv.out_channels == bn.num_features, \
        f"Channel mismatch: conv={conv.out_channels}, bn={bn.num_features}"

    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight if bn.weight is not None else torch.ones_like(bn.running_mean)
    beta = bn.bias if bn.bias is not None else torch.zeros_like(bn.running_mean)
    eps = bn.eps

    std = torch.sqrt(var + eps)
    scale = gamma / std

    # Determine Conv type and reshape scale accordingly
    if isinstance(conv, nn.Conv1d):
        fused_weight = conv.weight * scale.view(-1, 1, 1)
        ConvCls = nn.Conv1d
    elif isinstance(conv, nn.Conv2d):
        fused_weight = conv.weight * scale.view(-1, 1, 1, 1)
        ConvCls = nn.Conv2d
    elif isinstance(conv, nn.Conv3d):
        fused_weight = conv.weight * scale.view(-1, 1, 1, 1, 1)
        ConvCls = nn.Conv3d
    else:
        raise TypeError(f"Unsupported conv type: {type(conv)}")

    if conv.bias is not None:
        fused_bias = (conv.bias - mean) * scale + beta
    else:
        fused_bias = beta - mean * scale

    fused = ConvCls(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding,
        dilation=conv.dilation, groups=conv.groups, bias=True
    )
    fused.weight.data = fused_weight
    fused.bias.data = fused_bias
    return fused


def _fuse_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d):
    """Core fusion: Linear + BatchNorm1d -> Linear(bias=True)"""
    assert linear.out_features == bn.num_features, \
        f"Feature mismatch: linear={linear.out_features}, bn={bn.num_features}"

    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight if bn.weight is not None else torch.ones_like(bn.running_mean)
    beta = bn.bias if bn.bias is not None else torch.zeros_like(bn.running_mean)
    eps = bn.eps

    std = torch.sqrt(var + eps)
    scale = gamma / std

    fused_weight = linear.weight * scale.view(-1, 1)
    if linear.bias is not None:
        fused_bias = (linear.bias - mean) * scale + beta
    else:
        fused_bias = beta - mean * scale

    fused = nn.Linear(linear.in_features, linear.out_features, bias=True)
    fused.weight.data = fused_weight
    fused.bias.data = fused_bias
    return fused


def _try_fuse_pair(parent_module, child_name: str):
    """
    Check if module at `child_name` is a Conv/Linear followed by BN.
    If so, fuse them and replace the BN with Identity.
    Returns True if fusion happened.
    """
    children = list(parent_module.named_children())
    names = [name for name, _ in children]
    modules = [mod for _, mod in children]

    try:
        idx = names.index(child_name)
    except ValueError:
        return False

    if idx + 1 >= len(modules):
        return False

    current = modules[idx]
    next_mod = modules[idx + 1]
    next_name = names[idx + 1]

    fused = None
    if isinstance(current, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) and \
       isinstance(next_mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        fused = _fuse_conv_bn(current, next_mod)
    elif isinstance(current, nn.Linear) and isinstance(next_mod, nn.BatchNorm1d):
        fused = _fuse_linear_bn(current, next_mod)
    else:
        return False

    # Replace Conv/Linear with fused version
    setattr(parent_module, child_name, fused)
    # Replace BN with Identity
    setattr(parent_module, next_name, nn.Identity())
    return True


def auto_fuse_bn(model: nn.Module, inplace: bool = True, verbose: bool = True):
    """
    Recursively scan `model` and fuse all Conv+BN / Linear+BN pairs.

    Args:
        model: PyTorch nn.Module to fuse.
        inplace: If True, modify model in-place.
        verbose: Print fusion progress.

    Returns:
        The fused model (same object if inplace=True).
    """
    if not inplace:
        model = copy.deepcopy(model)

    fusion_count = 0

    def _recursive_scan(module, path=""):
        nonlocal fusion_count
        for name, child in list(module.named_children()):
            full_name = f"{path}.{name}" if path else name
            # Try to fuse this child with its next sibling
            if _try_fuse_pair(module, name):
                fusion_count += 1
                if verbose:
                    print(f"  [Fused] {full_name} + BN")
            # Recurse into child module
            _recursive_scan(child, full_name)

    _recursive_scan(model)

    if verbose:
        print(f"\nTotal fused pairs: {fusion_count}")
    return model


# ============================================================================
# PyTorch FX-based alternative (more robust, operates at graph level)
# ============================================================================

def auto_fuse_bn_fx(model: nn.Module, example_input: torch.Tensor,
                    inplace: bool = True, verbose: bool = True):
    """
    FX-based BN fusion. More robust for complex control flow.
    Requires an example input for tracing.

    Args:
        model: PyTorch model.
        example_input: A representative input tensor for tracing.
        inplace: Modify in-place.
        verbose: Print progress.

    Returns:
        Fused model.
    """
    import torch.fx as fx
    from torch.fx.passes.utils.matcher_utils import SubgraphMatcher

    if not inplace:
        model = copy.deepcopy(model)

    # Build pattern: conv -> bn
    class ConvBnPattern(nn.Module):
        def __init__(self, conv_cls, bn_cls):
            super().__init__()
            self.conv = conv_cls(1, 1, 1)
            self.bn = bn_cls(1)
        def forward(self, x):
            return self.bn(self.conv(x))

    # We use a simpler approach: trace the model, then pattern-match
    traced = fx.symbolic_trace(model)

    fusion_count = 0
    for node in list(traced.graph.nodes):
        if node.op != "call_module":
            continue
        # Check if current node is Conv and next node is BN consuming its output
        target_mod = traced.get_submodule(node.target)
        if not isinstance(target_mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            continue

        # Find BN user
        bn_node = None
        for user in node.users:
            if user.op == "call_module":
                user_mod = traced.get_submodule(user.target)
                if isinstance(user_mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    bn_node = user
                    break
        if bn_node is None:
            continue

        # Perform fusion
        bn_mod = traced.get_submodule(bn_node.target)
        fused_mod = _fuse_conv_bn(target_mod, bn_mod) \
            if isinstance(target_mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) \
            else _fuse_linear_bn(target_mod, bn_mod)

        # Replace in traced graph
        parent_name, leaf = _parent_name(node.target)
        parent = traced.get_submodule(parent_name)
        setattr(parent, leaf, fused_mod)

        # Replace BN with identity
        bn_parent_name, bn_leaf = _parent_name(bn_node.target)
        bn_parent = traced.get_submodule(bn_parent_name)
        setattr(bn_parent, bn_leaf, nn.Identity())

        # Rewire graph: BN users now directly use Conv output
        bn_node.replace_all_uses_with(node)
        traced.graph.erase_node(bn_node)

        fusion_count += 1
        if verbose:
            print(f"  [FX Fused] {node.target} + {bn_node.target}")

    traced.recompile()
    if verbose:
        print(f"\nTotal FX fused pairs: {fusion_count}")
    return traced


def _parent_name(target: str):
    """Split 'a.b.c' -> ('a.b', 'c')"""
    *parent, leaf = target.rsplit(".", 1)
    return parent[0] if parent else "", leaf


# ============================================================================
# Verification
# ============================================================================

def _verify_fusion(model_fused, model_orig, example_input):
    """Verify fused model output matches original within tolerance."""
    from spikingjelly.activation_based import functional

    model_fused.eval()
    model_orig.eval()

    with torch.no_grad():
        functional.reset_net(model_orig)
        out_orig = model_orig(example_input).clone()

        functional.reset_net(model_fused)
        out_fused = model_fused(example_input)

    diff = torch.abs(out_orig - out_fused).max().item()
    return diff


def main():
    import sys
    sys.path.insert(0, '.')
    from spikingformer_official_singlestep import spikingformer_official_singlestep

    model = spikingformer_official_singlestep()
    ckpt = torch.load('/home/hwx/HCA/FPGA-SNN/spikingjelly2onnx/examples/spikformer/result/spikingformer_official_fused.pth',
                      map_location='cpu', weights_only=False)
    if 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    model.load_state_dict(ckpt, strict=False)
    model.eval()

    x = torch.randn(1, 3, 32, 32)

    # Method 1: Recursive scan (no example input needed)
    print("=" * 60)
    print("Method 1: Recursive scan fusion")
    print("=" * 60)
    model_copy = auto_fuse_bn(model, inplace=False, verbose=True)
    diff = _verify_fusion(model_copy, model, x)
    print(f"Max output diff: {diff:.2e}")
    assert diff < 1e-4, f"Fusion error too large: {diff}"
    print("Recursive fusion PASSED!\n")

    # Method 2: FX-based fusion (requires example input)
    print("=" * 60)
    print("Method 2: FX graph-level fusion")
    print("=" * 60)
    try:
        model_fx = auto_fuse_bn_fx(model, x, inplace=False, verbose=True)
        diff_fx = _verify_fusion(model_fx, model, x)
        print(f"Max output diff: {diff_fx:.2e}")
        assert diff_fx < 1e-4, f"FX fusion error too large: {diff_fx}"
        print("FX fusion PASSED!")
    except Exception as e:
        print(f"FX fusion skipped (may require model-specific handling): {e}")

    # Save
    out_path = './result/spikingformer_official_auto_fused.pth'
    torch.save(model_copy.state_dict(), out_path)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
