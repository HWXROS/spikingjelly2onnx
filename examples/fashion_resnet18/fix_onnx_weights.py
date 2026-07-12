#!/usr/bin/env python3
"""
Fix ONNX Conv weights by re-calculating BN-fused weights from PyTorch state_dict.
ONNX export fuses Conv+BN but may corrupt weights due to custom op side-effects.
"""

import onnx
import numpy as np
import torch
import argparse
from pathlib import Path


def fix_onnx_weights(onnx_path, pth_path, output_path):
    """Replace ONNX Conv weights/bias with correctly fused values from PyTorch."""
    
    print(f"Loading PyTorch model from {pth_path}")
    checkpoint = torch.load(pth_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    
    print(f"Loading ONNX model from {onnx_path}")
    onnx_model = onnx.load(onnx_path)
    
    # Build mapping from ONNX initializer names to tensors
    init_map = {init.name: init for init in onnx_model.graph.initializer}
    
    # ResNet18 layer mapping: ONNX Conv name -> PyTorch layer name
    # ONNX structure (after BN fusion):
    #   /model/conv1/Conv -> conv1 + bn1
    #   /model/layer1/layer1.0/conv1/Conv -> layer1.0.conv1 + layer1.0.bn1
    #   /model/layer1/layer1.0/conv2/Conv -> layer1.0.conv2 + layer1.0.bn2
    #   /model/layer1/layer1.1/conv1/Conv -> layer1.1.conv1 + layer1.1.bn1
    #   ...
    #   /model/layer4/layer4.1/conv2/Conv -> layer4.1.conv2 + layer4.1.bn2
    #   /model/fc/Gemm -> fc (no BN)
    #   downsample convs: e.g., layer2.0.downsample.0
    
    conv_mapping = []
    
    # Parse ONNX nodes to build mapping
    for node in onnx_model.graph.node:
        if node.op_type == 'Conv':
            onnx_name = node.name
            weight_init = node.input[1]
            bias_init = node.input[2] if len(node.input) > 2 else None
            
            # Map ONNX node name to PyTorch layer name
            # ONNX: /model/layer1/layer1.0/conv1/Conv -> PyTorch: layer1.0.conv1
            # ONNX: /model/conv1/Conv -> PyTorch: conv1
            pt_name = onnx_name.replace('/model/', '').replace('/Conv', '')
            # Remove duplicate layer prefix: layer1/layer1.0 -> layer1.0
            parts = pt_name.split('/')
            cleaned_parts = []
            for i, p in enumerate(parts):
                if i > 0 and p == parts[i-1].split('.')[0]:
                    # Skip duplicate prefix like 'layer1' before 'layer1.0'
                    continue
                cleaned_parts.append(p)
            pt_name = '.'.join(cleaned_parts)
            # Handle downsample: layer2.0.downsample.0 (already correct)
            pt_name = pt_name.replace('downsample.downsample.0', 'downsample.0')
            
            conv_mapping.append({
                'onnx_node': onnx_name,
                'weight_init': weight_init,
                'bias_init': bias_init,
                'pt_name': pt_name,
            })
    
    print(f"Found {len(conv_mapping)} Conv layers in ONNX")
    
    fixed_count = 0
    for mapping in conv_mapping:
        pt_name = mapping['pt_name']
        weight_init_name = mapping['weight_init']
        bias_init_name = mapping['bias_init']
        
        # Check if PyTorch has this layer
        weight_key = f'{pt_name}.weight'
        if weight_key not in state_dict:
            print(f"  Warning: {weight_key} not found in state_dict, skipping {pt_name}")
            continue
        
        w = state_dict[weight_key].numpy()
        
        # Determine BN layer name
        if 'downsample.0' in pt_name:
            bn_name = pt_name.replace('downsample.0', 'downsample.1')
        else:
            # e.g., layer1.0.conv1 -> layer1.0.bn1
            parts = pt_name.split('.')
            if parts[-1].startswith('conv'):
                bn_num = parts[-1][-1]  # '1' or '2'
                bn_name = '.'.join(parts[:-1]) + f'.bn{bn_num}'
            else:
                # conv1 -> bn1
                bn_name = pt_name.replace('conv', 'bn')
        
        # Check if BN exists
        bn_weight_key = f'{bn_name}.weight'
        if bn_weight_key not in state_dict:
            # No BN (e.g., fc layer)
            print(f"  {pt_name}: no BN, keeping original weight")
            continue
        
        bn_w = state_dict[bn_weight_key].numpy()
        bn_b = state_dict[f'{bn_name}.bias'].numpy()
        bn_rm = state_dict[f'{bn_name}.running_mean'].numpy()
        bn_rv = state_dict[f'{bn_name}.running_var'].numpy()
        eps = 1e-5
        
        # Calculate fused weight and bias
        scale = bn_w / np.sqrt(bn_rv + eps)
        
        # Reshape scale for broadcasting
        if w.ndim == 4:  # Conv2d [out_ch, in_ch, kH, kW]
            scale_reshaped = scale.reshape(-1, 1, 1, 1)
        elif w.ndim == 2:  # Linear [out_feat, in_feat]
            scale_reshaped = scale.reshape(-1, 1)
        else:
            scale_reshaped = scale
        
        fused_w = w * scale_reshaped
        
        # Calculate fused bias
        if bias_init_name and bias_init_name in init_map:
            # Original Conv has bias (from fused BN)
            fused_b = (0.0 - bn_rm) * scale + bn_b  # if original bias was 0
        else:
            fused_b = bn_b - bn_rm * scale
        
        # Replace in ONNX
        weight_init = init_map[weight_init_name]
        weight_init.raw_data = fused_w.astype(np.float32).tobytes()
        
        if bias_init_name and bias_init_name in init_map:
            bias_init = init_map[bias_init_name]
            bias_init.raw_data = fused_b.astype(np.float32).tobytes()
        
        print(f"  Fixed {pt_name}: weight scale ratio = {scale[0]:.4f}")
        fixed_count += 1
    
    print(f"\nFixed {fixed_count} layers")
    
    # Save
    onnx.save(onnx_model, output_path)
    print(f"Saved fixed ONNX to {output_path}")
    
    # Verify
    print("\nVerification:")
    verify_model = onnx.load(output_path)
    for init in verify_model.graph.initializer:
        if init.name == 'onnx::Conv_193':
            w = np.frombuffer(init.raw_data, dtype=np.float32)
            print(f"  conv1 weight first val: {w[0]:.6f}")
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', default='fashion_resnet18_result/fashion_resnet18_finetuned_hca.onnx')
    parser.add_argument('--pth', default='fashion_resnet18_result/fashion_resnet18.pth')
    parser.add_argument('--output', default='fashion_resnet18_result/fashion_resnet18_snn_fixed_v2.onnx')
    args = parser.parse_args()
    
    fix_onnx_weights(args.onnx, args.pth, args.output)
