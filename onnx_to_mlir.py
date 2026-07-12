#!/usr/bin/env python3
"""
简化版 ONNX → Torch MLIR 转换器
将 ONNX 模型转换为 torch-operator MLIR 格式（兼容 torch-mlir-opt）
"""

import sys
import onnx
from onnx import numpy_helper
import numpy as np


def onnx_dtype_to_mlir(dtype):
    """ONNX 数据类型 → MLIR 类型字符串"""
    mapping = {
        onnx.TensorProto.FLOAT: "f32",
        onnx.TensorProto.DOUBLE: "f64",
        onnx.TensorProto.INT32: "si32",
        onnx.TensorProto.INT64: "si64",
        onnx.TensorProto.UINT8: "ui8",
        onnx.TensorProto.INT8: "si8",
        onnx.TensorProto.BOOL: "i1",
    }
    return mapping.get(dtype, f"unknown_dtype_{dtype}")


def shape_to_mlir(shape, sep=","):
    """ONNX shape → MLIR shape 字符串"""
    dims = []
    for d in shape.dim:
        if d.dim_value:
            dims.append(str(d.dim_value))
        elif d.dim_param:
            dims.append("?")
        else:
            dims.append("?")
    return sep.join(dims)


def tensor_type_to_mlir(tt):
    """ONNX TypeProto.Tensor → MLIR 类型字符串"""
    shape_str = shape_to_mlir(tt.shape)
    dtype_str = onnx_dtype_to_mlir(tt.elem_type)
    return f"!torch.vtensor<[{shape_str}],{dtype_str}>"


def value_info_to_mlir(vi):
    """ONNX ValueInfoProto → MLIR 类型字符串"""
    tt = vi.type.tensor_type
    return tensor_type_to_mlir(tt)


def attr_to_mlir(attr):
    """ONNX AttributeProto → MLIR 属性字符串"""
    name = attr.name
    
    if attr.type == onnx.AttributeProto.FLOAT:
        return f'torch.onnx.{name} = {attr.f:.6e} : f32'
    elif attr.type == onnx.AttributeProto.INT:
        return f'torch.onnx.{name} = {attr.i} : si64'
    elif attr.type == onnx.AttributeProto.STRING:
        return f'torch.onnx.{name} = "{attr.s.decode("utf-8")}"'
    elif attr.type == onnx.AttributeProto.TENSOR:
        # 张量属性（通常是常量）
        arr = numpy_helper.to_array(attr.t)
        shape = "x".join(str(s) for s in arr.shape) if arr.shape else ""
        dtype = onnx_dtype_to_mlir(attr.t.data_type)
        # 简化为 dense_resource 引用
        return f'torch.onnx.{name} = dense_resource<_{name}> : tensor<{shape}{dtype}>'
    elif attr.type == onnx.AttributeProto.FLOATS:
        vals = ", ".join(f"{f:.6e}" for f in attr.floats)
        return f'torch.onnx.{name} = [{vals}]'
    elif attr.type == onnx.AttributeProto.INTS:
        vals = ", ".join(f"{i} : si64" for i in attr.ints)
        return f'torch.onnx.{name} = [{vals}]'
    elif attr.type == onnx.AttributeProto.STRINGS:
        vals = ", ".join(f'"{s.decode("utf-8")}"' for s in attr.strings)
        return f'torch.onnx.{name} = [{vals}]'
    else:
        return f'/* unsupported attr type {attr.type} */'


def convert(onnx_path, mlir_path):
    model = onnx.load(onnx_path)
    model = onnx.shape_inference.infer_shapes(model)
    
    graph = model.graph
    
    # 收集所有 value_info 的类型映射
    type_map = {}
    for vi in graph.input:
        type_map[vi.name] = value_info_to_mlir(vi)
    for vi in graph.output:
        type_map[vi.name] = value_info_to_mlir(vi)
    for vi in graph.value_info:
        type_map[vi.name] = value_info_to_mlir(vi)
    
    # 收集初始化器（权重）
    initializers = {}
    resources = {}
    for init in graph.initializer:
        initializers[init.name] = init
        arr = numpy_helper.to_array(init)
        shape = "x".join(str(s) for s in arr.shape) if arr.shape else ""
        dtype = onnx_dtype_to_mlir(init.data_type)
        tensor_type = f"tensor<{shape}x{dtype}>" if shape else f"tensor<{dtype}>"
        safe_name = init.name.replace("::", "__")
        resources[safe_name] = (tensor_type, arr.tobytes())
        # 同时创建一个原始名到安全名的映射
        if init.name != safe_name:
            pass  # 我们直接用安全名存储
    
    # 收集常量节点
    constants = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    arr = numpy_helper.to_array(attr.t)
                    shape = "x".join(str(s) for s in arr.shape) if arr.shape else ""
                    dtype = onnx_dtype_to_mlir(attr.t.data_type)
                    tensor_type = f"tensor<{shape}x{dtype}>" if shape else f"tensor<{dtype}>"
                    safe_name = node.output[0].replace("::", "__")
                    resources[safe_name] = (tensor_type, arr.tobytes())
    
    lines = []
    lines.append("module {")
    
    # 函数签名
    input_types = [value_info_to_mlir(vi) for vi in graph.input]
    output_types = [value_info_to_mlir(vi) for vi in graph.output]
    
    input_args = ", ".join(f"%arg{i}: {t}" for i, t in enumerate(input_types))
    output_type = output_types[0] if len(output_types) == 1 else f"tuple<{', '.join(output_types)}>"
    
    # opset 信息
    opset_strs = []
    for opset in model.opset_import:
        if opset.domain:
            opset_strs.append(f'torch.onnx_meta.opset_versions = {{"{opset.domain}" = {opset.version} : si64}}')
        else:
            opset_strs.append(f'torch.onnx_meta.opset_version = {opset.version} : si64')
    
    attrs = ", ".join([
        f'torch.onnx_meta.ir_version = {model.ir_version} : si64',
        *opset_strs,
        'torch.onnx_meta.producer_name = "pytorch"',
        'torch.onnx_meta.producer_version = "2.11.0"'
    ])
    
    lines.append(f'  func.func @main_graph({input_args}) -> {output_type} attributes {{{attrs}}} {{')
    
    # 值到变量名的映射
    value_map = {}
    # 输入值
    for i, inp in enumerate(graph.input):
        value_map[inp.name] = f"%arg{i}"
    
    # 生成下一个可用的 SSA 值名
    next_id = 0
    def fresh_name():
        nonlocal next_id
        name = f"%{next_id}"
        next_id += 1
        return name
    
    # 初始化器作为常量
    for name, init in initializers.items():
        arr = numpy_helper.to_array(init)
        shape = "x".join(str(s) for s in arr.shape) if arr.shape else ""
        dtype = onnx_dtype_to_mlir(init.data_type)
        var = fresh_name()
        value_map[name] = var
        safe_name = name.replace("::", "__")
        tensor_type = resources[safe_name][0]
        lines.append(f'    {var} = torch.operator "onnx.Constant"() {{torch.onnx.value = dense_resource<_{safe_name}> : {tensor_type}}} : () -> {type_map.get(name, "!torch.vtensor<[],f32>")} ')
    
    # 处理节点
    for node in graph.node:
        op_type = node.op_type
        inputs = [value_map.get(i, f"/* missing {i} */") for i in node.input]
        outputs = node.output
        
        # 属性
        attrs_str = ", ".join(attr_to_mlir(a) for a in node.attribute)
        if attrs_str:
            attrs_str = f" {{{attrs_str}}}"
        else:
            attrs_str = ""
        
        # 输入类型
        input_types_str = ", ".join(type_map.get(i, "!torch.vtensor<[],f32>") for i in node.input)
        
        # 输出类型
        output_types_str = ", ".join(type_map.get(o, "!torch.vtensor<[],f32>") for o in node.output)
        
        if op_type == "Constant":
            # 常量节点已在初始化器中处理，跳过
            if not outputs[0] in value_map:
                var = fresh_name()
                value_map[outputs[0]] = var
                # 查找常量值
                for attr in node.attribute:
                    if attr.name == "value":
                        arr = numpy_helper.to_array(attr.t)
                        shape = "x".join(str(s) for s in arr.shape) if arr.shape else ""
                        dtype = onnx_dtype_to_mlir(attr.t.data_type)
                        safe_name = outputs[0].replace("::", "__")
                        tensor_type = resources[safe_name][0]
                        lines.append(f'    {var} = torch.operator "onnx.Constant"() {{torch.onnx.value = dense_resource<_{safe_name}> : {tensor_type}}} : () -> {type_map.get(outputs[0], "!torch.vtensor<[],f32>")} ')
            continue
        
        # 普通算子
        out_vars = []
        for o in outputs:
            var = fresh_name()
            value_map[o] = var
            out_vars.append(var)
        
        out_str = ", ".join(out_vars) if len(out_vars) > 1 else out_vars[0]
        in_str = ", ".join(inputs) if len(inputs) > 1 else (inputs[0] if inputs else "")
        
        # 自定义算子的 domain
        domain = node.domain if hasattr(node, 'domain') and node.domain else ""
        if domain and domain != "ai.onnx":
            op_name = f"{domain}::{op_type}"
        else:
            op_name = op_type
        
        lines.append(f'    {out_str} = torch.operator "onnx.{op_name}"({in_str}){attrs_str} : ({input_types_str}) -> {output_types_str} ')
    
    # 返回值
    ret_vals = [value_map[o.name] for o in graph.output]
    ret_str = ", ".join(ret_vals) if len(ret_vals) > 1 else ret_vals[0]
    ret_type = output_types[0] if len(output_types) == 1 else f"tuple<{', '.join(output_types)}>"
    lines.append(f'    return {ret_str} : {ret_type}')
    lines.append("  }")
    lines.append("}")
    
    # 添加 dense_resource 数据
    if resources:
        lines.append("")
        lines.append("{-#")
        lines.append("  dialect_resources: {")
        lines.append("    builtin: {")
        for name, (tensor_type, data) in resources.items():
            # 将二进制数据编码为十六进制
            hex_data = data.hex()
            lines.append(f'      _{name}: "0x08000000{hex_data}"')
        lines.append("    }")
        lines.append("  }")
        lines.append("#-}")
    
    with open(mlir_path, "w") as f:
        f.write("\n".join(lines))
    
    print(f"MLIR written to {mlir_path}")
    print(f"Total nodes: {len(graph.node)}")
    print(f"Total initializers: {len(graph.initializer)}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python onnx_to_mlir.py <input.onnx> <output.mlir>")
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
