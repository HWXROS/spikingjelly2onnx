#!/usr/bin/env python3
"""
导出 Spiking ResNet18 为 ONNX + MLIR
"""

import torch
import sys
import os

# 添加 spiking_mlir 到路径（如果通过 pip 安装则不需要）
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'spiking_mlir_main'))

from spikingjelly.activation_based.model import spiking_resnet
from spikingjelly.activation_based import neuron, surrogate, functional
from spiking_mlir import import_onnx_model


def export_resnet18(output_dir="./result"):
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Loading Spiking ResNet18...")
    print("=" * 60)
    
    # 加载 Spiking ResNet18
    # pretrained=True 加载 torchvision ResNet18 的预训练权重
    model = spiking_resnet.spiking_resnet18(
        pretrained=True,
        spiking_neuron=neuron.IFNode,
        surrogate_function=surrogate.ATan(),
        detach_reset=True
    )
    
    # 设置为 eval 模式（BN 参数固定）
    model.eval()
    
    # 注意：不调用 set_step_mode，保持默认单步模式
    # FHCA 的时间步循环在 host 代码中实现，ONNX 只包含单帧计算图
    
    print(f"Model loaded: {type(model).__name__}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 导出 ONNX + MLIR
    # 输入形状: (N, C, H, W) = (1, 3, 224, 224) — 单帧
    print("\n" + "=" * 60)
    print("Exporting ONNX + MLIR...")
    print("=" * 60)
    
    onnx_path = os.path.join(output_dir, "resnet18.onnx")
    mlir_path = os.path.join(output_dir, "resnet18.mlir")
    
    try:
        import_onnx_model(
            model=model,
            input_shape=(1, 3, 224, 224),  # [N, C, H, W] — 单帧
            output_path=onnx_path,
            mlir_output_path=mlir_path,
            core_layer=None  # 导出整个模型
        )
        print(f"\n✅ ONNX + MLIR Export successful!")
        print(f"ONNX: {onnx_path}")
        print(f"MLIR: {mlir_path}")
        
        # 检查 ONNX 结构
        print("\n" + "=" * 60)
        print("ONNX Structure Analysis")
        print("=" * 60)
        analyze_onnx(onnx_path)
        
        return True
        
    except Exception as e:
        error_str = str(e)
        if "torch_mlir" in error_str or "No module named 'torch_mlir'" in error_str:
            # ONNX 导出成功但 MLIR 导出失败（缺少 torch_mlir）
            print(f"\n⚠️  ONNX exported successfully, but MLIR export failed:")
            print(f"   {error_str}")
            print(f"\n📄 ONNX file is available at: {onnx_path}")
            
            # 仍然分析 ONNX 结构
            print("\n" + "=" * 60)
            print("ONNX Structure Analysis")
            print("=" * 60)
            analyze_onnx(onnx_path)
            
            return True  # ONNX 导出成功，视为部分成功
        else:
            print(f"\n❌ Export failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def analyze_onnx(onnx_path):
    """分析 ONNX 模型中的算子类型"""
    try:
        import onnx
        model = onnx.load(onnx_path)
        
        # 统计算子
        op_types = {}
        custom_ops = []
        for node in model.graph.node:
            op_type = node.op_type
            domain = node.domain if hasattr(node, 'domain') else ''
            
            if domain and domain != 'ai.onnx':
                custom_ops.append(f"{domain}::{op_type}")
                op_types[f"[{domain}] {op_type}"] = op_types.get(f"[{domain}] {op_type}", 0) + 1
            else:
                op_types[op_type] = op_types.get(op_type, 0) + 1
        
        print(f"\nTotal nodes: {len(model.graph.node)}")
        print(f"\nOperator breakdown:")
        for op, count in sorted(op_types.items(), key=lambda x: -x[1]):
            marker = ""
            if op == "Add":
                marker = " ← Residual connection"
            elif op == "BatchNormalization":
                marker = " ← BN layer"
            elif op == "GlobalAveragePool":
                marker = " ← AdaptiveAvgPool"
            elif "HcaSnn" in op:
                marker = " ← Custom SNN op"
            print(f"  {op:30s} x{count:3d}{marker}")
        
        if custom_ops:
            print(f"\nCustom ops: {set(custom_ops)}")
            
        # 检查输入输出
        print(f"\nInputs:")
        for inp in model.graph.input:
            dims = [d.dim_value if d.dim_value else d.dim_param for d in inp.type.tensor_type.shape.dim]
            print(f"  {inp.name}: {dims}")
        
        print(f"\nOutputs:")
        for out in model.graph.output:
            dims = [d.dim_value if d.dim_value else d.dim_param for d in out.type.tensor_type.shape.dim]
            print(f"  {out.name}: {dims}")
            
    except ImportError:
        print("onnx package not installed, skipping analysis")
    except Exception as e:
        print(f"Analysis error: {e}")


if __name__ == "__main__":
    export_resnet18()
