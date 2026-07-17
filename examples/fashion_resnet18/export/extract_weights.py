#!/usr/bin/env python3
"""
Final: Map ONNX weights → DDR v697 buffer for HLS C-Sim.
- 20 conv layers: DDR goes (bias, weight) per layer, ONNX goes (weight, bias)
- 1 fc layer: DDR has fc.weight at 2961664, fc.bias at 3761664
"""
import onnx
import numpy as np
import re, os

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../result')
ONNX_PATH = os.path.join(OUTPUT_DIR, 'fashion_resnet18_hca.onnx')
HLS_PATH = os.path.join(OUTPUT_DIR, 'hls_v12_new.cpp')

# Load ONNX
model = onnx.load(ONNX_PATH)
init_map = {}
for init in model.graph.initializer:
    arr = np.frombuffer(init.raw_data, dtype=np.float32).reshape(init.dims)
    init_map[init.name] = arr

onnx_weight = [n for n in init_map if n.endswith('.weight')]
onnx_bias = [n for n in init_map if n.endswith('.bias')]
print(f"ONNX: {len(onnx_weight)} weights + {len(onnx_bias)} biases")

# Parse hls.cpp
with open(HLS_PATH, 'r') as f:
    content = f.read()

kernel_sigs = {}
for match in re.finditer(r'void kernel(\d+)\(([^)]*)\)\s*\{', content):
    kid = int(match.group(1))
    params = [p.strip() for p in match.group(2).split(',')]
    kernel_sigs[kid] = params

control_start = content.find('void control(')
control_body = content[control_start:]

v697_ptrs = {}
for match in re.finditer(
    r'auto\s+(v\d+)\s*=\s*reinterpret_cast<([^>]+)>\s*\(\s*v697\s*\+\s*(\d+)\s*\)',
    control_body
):
    v697_ptrs[match.group(1)] = (int(match.group(3)), match.group(2))

# Extract DDR weight regions
kernel_calls_with_v697 = []
for match in re.finditer(r'kernel(\d+)\(([^)]+)\)', control_body):
    kid = int(match.group(1))
    args = [a.strip() for a in match.group(2).split(',')]
    for arg in args:
        if arg in v697_ptrs:
            offset, cast_str = v697_ptrs[arg]
            # Skip activation buffers (offset < 5M), keep fc and pooling layers
            if offset <= 5000000 and offset not in (2961664, 3761664, 3121664):
                break
            sig = kernel_sigs.get(kid, [])
            v697_idx = args.index(arg)
            if v697_idx < len(sig):
                param_type = sig[v697_idx]
                shape_match = re.findall(r'\[(\d+)\]', param_type)
                if shape_match:
                    dims = [int(d) for d in shape_match]
                    kernel_calls_with_v697.append((kid, offset, tuple(dims), np.prod(dims)))
            break

# Classify and dedup by (offset, dims)
seen = set()
ddr_bias = []
ddr_weight_conv = []
ddr_weight_fc = None
ddr_extra = []

for kid, offset, dims, nf in kernel_calls_with_v697:
    key = (offset, dims)
    if key in seen:
        continue
    seen.add(key)

    if len(dims) == 1:
        ddr_bias.append((offset, dims, nf, kid))
    elif dims == (512, 10):
        ddr_weight_fc = (offset, dims, nf, kid)
    elif dims == (3, 3):
        ddr_extra.append((offset, dims, nf, kid))
    else:
        ddr_weight_conv.append((offset, dims, nf, kid))

# Sort by offset (should already be in order)
ddr_bias.sort(key=lambda x: x[0], reverse=True)  # large offsets first
ddr_weight_conv.sort(key=lambda x: x[0], reverse=True)

print(f"DDR: {len(ddr_bias)} bias + {len(ddr_weight_conv)} conv_weight + 1 fc_weight + {len(ddr_extra)} extra")

# Build buffer
buffer = np.zeros(102852096, dtype=np.float32)

print(f"\n{'Layer':<35} {'ONNX Weight':<25} {'ONNX Bias':<12} {'DDR(W)':<12} {'DDR(B)':<12} {'Status':<8}")
print("="*104)

all_ok = True

# Match conv layers (pair bias then weight per layer)
for i in range(len(ddr_weight_conv)):
    w_off, w_dims, w_n, w_kid = ddr_weight_conv[i]
    b_off, b_dims, b_n, b_kid = ddr_bias[i]

    w_name = onnx_weight[i]
    b_name = onnx_bias[i]
    w_data = init_map[w_name].flatten()
    b_data = init_map[b_name].flatten()

    ok = True
    if len(w_data) != w_n:
        print(f"  SIZE MISMATCH weight: {w_name}: ONNX={len(w_data)}, DDR={w_n}, dims={w_dims}")
        ok = False
    if len(b_data) != b_n:
        print(f"  SIZE MISMATCH bias: {b_name}: ONNX={len(b_data)}, DDR={b_n}, dims={b_dims}")
        ok = False

    if ok:
        buffer[w_off:w_off + len(w_data)] = w_data
        buffer[b_off:b_off + len(b_data)] = b_data

    layer = w_name.replace('.weight','').replace('model.','')
    print(f"{layer:<35} {str(w_dims):<25} {str(b_dims):<12} {w_off:<12} {b_off:<12} {'OK' if ok else 'FAIL'}")
    all_ok = all_ok and ok

# FC layer
print(f"\n{'fc (fully connected)':<35} {'[512][10](DDR)':<25} {'[10]':<12}", end='')
fc_w_off, fc_w_dims, fc_w_n, fc_w_kid = ddr_weight_fc
fc_b_off, fc_b_dims, fc_b_n, fc_b_kid = ddr_bias[-1]

fc_w_name = onnx_weight[-1]
fc_b_name = onnx_bias[-1]
fc_w_data = init_map[fc_w_name].flatten()  # [10][512]
fc_w_data_t = fc_w_data.reshape(10, 512).T.flatten()  # → [512][10]
fc_b_data = init_map[fc_b_name].flatten()

ok = True
if len(fc_w_data_t) != fc_w_n:
    print(f"  SIZE MISMATCH fc.weight: ONNX={len(fc_w_data_t)}, DDR={fc_w_n}")
    ok = False
if len(fc_b_data) != fc_b_n:
    print(f"  SIZE MISMATCH fc.bias: ONNX={len(fc_b_data)}, DDR={fc_b_n}")
    ok = False

if ok:
    buffer[fc_w_off:fc_w_off + len(fc_w_data_t)] = fc_w_data_t
    buffer[fc_b_off:fc_b_off + len(fc_b_data)] = fc_b_data
print(f"{fc_w_off:<12} {fc_b_off:<12} {'OK' if ok else 'FAIL'}")
all_ok = all_ok and ok

# Save
buffer_path = os.path.join(OUTPUT_DIR, 'v697_weights.bin')
buffer.astype(np.float32).tofile(buffer_path)
nonzero = np.count_nonzero(buffer)
nonzero_bytes = nonzero * 4

print(f"\n{'='*50}")
print(f"Saved: {buffer_path}")
print(f"Weighted regions filled: {nonzero} floats ({nonzero_bytes/1024/1024:.1f} MB)")
print(f"Total DDR: {102852096*4/1024/1024:.0f} MB")
print(f"Weight usage: {nonzero_bytes/(102852096*4)*100:.1f}%")
print(f"All matches OK: {all_ok}")

# Also save test images for the testbench
input_img_path = os.path.join(OUTPUT_DIR, 'test_image_0_label9.bin')
if os.path.exists(input_img_path):
    import shutil
    shutil.copy(input_img_path, os.path.join(OUTPUT_DIR, 'test_image.bin'))
    print(f"Copied test image for testbench use")

# Print summary for C-Sim testbench
print(f"\n=== For C-Sim Testbench ===")
print(f"v697 (weights): size={102852096}")
print(f"Weight offsets in use: {len(seen)} regions")
print(f"First weight offset: {min(o for o,_ in seen)}")
print(f"Last weight offset:  {max(o for o,_ in seen)}")
