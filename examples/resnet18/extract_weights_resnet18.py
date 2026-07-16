#!/usr/bin/env python3
"""
Extract ResNet18 (ImageNet) weights from ONNX → DDR v700 buffer for HLS C-Sim.
Model: spiking_resnet18(pretrained=True), 1000 classes, 224x224 input.

Approach:
- DDR conv weights/biases are at v700 offsets >= 24130816
- float(*) ptrs at those offsets = biases, [dims] ptrs = conv weights
- fc weight at 16085248, fc bias at 19412224
- ONNX order is topological; DDR order is reverse (last layer first, highest offset first)
"""
import onnx
import numpy as np
import re, os

OUTPUT_DIR = 'result'
ONNX_PATH = os.path.join(OUTPUT_DIR, 'resnet18.onnx')
HLS_PATH = os.path.join(OUTPUT_DIR, 'hls_v12.cpp')

# Load ONNX
print("Loading ONNX...")
model = onnx.load(ONNX_PATH)
init_map = {}
for init in model.graph.initializer:
    arr = np.frombuffer(init.raw_data, dtype=np.float32).reshape(init.dims)
    init_map[init.name] = arr

# Separate weights and biases, preserving topological order
onnx_w_names = [n for n in init_map if n.endswith('.weight')]
onnx_b_names = [n for n in init_map if n.endswith('.bias')]
print(f"ONNX: {len(onnx_w_names)} weights + {len(onnx_b_names)} biases")
assert len(onnx_w_names) == 21 and len(onnx_b_names) == 21

# Parse HLS for kernel signatures and v700 ptrs
with open(HLS_PATH, 'r') as f:
    content = f.read()

kernel_sigs = {}
for match in re.finditer(r'void kernel(\d+)\(([^)]*)\)\s*\{', content):
    kid = int(match.group(1))
    params = [p.strip() for p in match.group(2).split(',')]
    kernel_sigs[kid] = params

control_start = content.find('void control(')
control_body = content[control_start:]

# Find v700 pointers: name -> (offset, cast_str)
v700_ptrs = {}
for match in re.finditer(
    r'auto\s+(v\d+)\s*=\s*reinterpret_cast<([^>]+)>\s*\(\s*v700\s*\+\s*(\d+)\s*\)',
    control_body
):
    v700_ptrs[match.group(1)] = (int(match.group(3)), match.group(2))

print(f"Found {len(v700_ptrs)} v700 ptr definitions")

# Collect all v700 entries with offset >= REAL_WEIGHT_THRESH
# These are the actual conv weight/bias pairs
REAL_WEIGHT_THRESH = 24130816

# Group v700 entries by offset -> [(ptr_name, cast_str, [(kid, arg_idx, param_type)]), ...]
offset_info = {}  # offset -> [(ptr_name, cast_str)]
for pname, (offset, cast_str) in v700_ptrs.items():
    if offset >= REAL_WEIGHT_THRESH:
        if offset not in offset_info:
            offset_info[offset] = []
        offset_info[offset].append((pname, cast_str))

# Also get fc weight/bias offsets
for pname, (offset, cast_str) in v700_ptrs.items():
    if offset in (16085248, 19412224) and '*' not in cast_str:
        if offset not in offset_info:
            offset_info[offset] = []
        offset_info[offset].append((pname, cast_str))

print(f"\nDDR offsets with weight data: {len(offset_info)}")

# For each offset, find the kernel call context to get the tensor size
# We look at kernel calls that reference these pointers
ddr_bias = []       # (offset, num_elements)
ddr_weight_conv = []  # (offset, num_elements, cast_str)

for offset in sorted(offset_info.keys(), reverse=True):
    ptrs = offset_info[offset]

    for pname, cast_str in ptrs:
        # Find first kernel call where this ptr is used
        for match in re.finditer(r'kernel(\d+)\(([^)]*)\)', control_body):
            kid = int(match.group(1))
            args = [a.strip() for a in match.group(2).split(',')]
            if pname in args:
                sig = kernel_sigs.get(kid, [])
                arg_idx = args.index(pname)
                if arg_idx < len(sig):
                    param_type = sig[arg_idx]
                    shape_match = re.findall(r'\[(\d+)\]', param_type)
                    if shape_match:
                        dims = [int(d) for d in shape_match]
                        nf = int(np.prod(dims))
                        if cast_str == '*' or cast_str == 'float(*)':
                            # Bias: 1D param
                            ddr_bias.append((offset, nf, pname, kid, param_type))
                        else:
                            ddr_weight_conv.append((offset, nf, pname, kid, param_type, cast_str, dims))
                    else:
                        # float(*) param_type (bias)
                        nf = 1  # unknown, infer from ONNX later
                        ddr_bias.append((offset, nf, pname, kid, param_type))
                break

# Sort: descending offset (reverse topological)
ddr_bias.sort(key=lambda x: -x[0])
ddr_weight_conv.sort(key=lambda x: -x[0])

print(f"\nDDR conv weight entries: {len(ddr_weight_conv)}")
print(f"DDR bias entries: {len(ddr_bias)}")

assert len(ddr_weight_conv) == 20, f"Expected 20 DDR conv weights, got {len(ddr_weight_conv)}"
assert len(ddr_bias) >= 20, f"Expected at least 20 DDR biases, got {len(ddr_bias)}"

# Print entries for debugging
print(f"\n{'DDR Offset':>12} {'Type':<35} {'Num':>8} {'Kern':<6}")
print('-' * 65)
for entry in ddr_weight_conv[:5]:
    off, nf, pname, kid, ptype, cast_str, dims = entry
    print(f"{off:>12} {cast_str:<35} {nf:>8} {kid:<6}")
print("  ...")
for entry in ddr_weight_conv[-5:]:
    off, nf, pname, kid, ptype, cast_str, dims = entry
    print(f"{off:>12} {cast_str:<35} {nf:>8} {kid:<6}")

# Build buffer
BUFFER_SIZE = 118502656
buffer = np.zeros(BUFFER_SIZE, dtype=np.float32)

print(f"\n{'Layer':<50} {'ONNX W':<38} {'DDR W off':>10} {'Status':<8}")
print("=" * 110)

all_ok = True

# Match conv weights (sorted descending = first ONNX weight matches highest DDR offset)
for i in range(len(ddr_weight_conv)):
    w_off, w_nf, w_pname, w_kid, w_ptype, w_cast, w_dims = ddr_weight_conv[i]
    w_name = onnx_w_names[i]
    w_data = init_map[w_name].flatten()

    ok = True
    if len(w_data) != w_nf:
        # Try to infer the actual float count from the cast_str dimensions
        # cast_str might be like float(*)[64][3][3] → 64*3*3 = 576
        cast_dims = re.findall(r'\[(\d+)\]', w_cast)
        if cast_dims:
            inferred = int(np.prod([int(d) for d in cast_dims]))
            if inferred == len(w_data):
                print(f"  NOTE: {w_name}: ONNX={len(w_data)}, DDR decl={w_nf} (sig), cast={inferred} (OK)")
                w_nf = inferred
            else:
                print(f"  SIZE MISMATCH weight: {w_name}: ONNX={len(w_data)}, DDR sig={w_nf}, cast={inferred}")
                ok = False
        else:
            print(f"  SIZE MISMATCH weight: {w_name}: ONNX={len(w_data)}, DDR={w_nf}")
            ok = False

    if ok:
        buffer[w_off:w_off + len(w_data)] = w_data

    layer = w_name.replace('.weight', '').replace('model.', '')
    print(f"{layer:<50} {str(list(w_data.shape)):<38} {w_off:>10} {'OK' if ok else 'FAIL'}")
    all_ok = all_ok and ok

# Match biases
assert len(ddr_bias) >= 20, f"Expected 20+ biases, got {len(ddr_bias)}"
for i in range(20):
    b_off, b_nf, b_pname, b_kid, b_ptype = ddr_bias[i]
    b_name = onnx_b_names[i]
    b_data = init_map[b_name].flatten()

    ok = True
    if len(b_data) != b_nf and b_nf == 1:
        # float(*) param with unknown size — use ONNX size
        if b_nf == 1:
            pass  # we use inferred size from context
        b_nf = len(b_data)
    elif len(b_data) != b_nf:
        print(f"  SIZE MISMATCH bias: {b_name}: ONNX={len(b_data)}, DDR={b_nf}")
        ok = False

    if ok:
        buffer[b_off:b_off + len(b_data)] = b_data

    if i == 0 or i == 19 or (i < 5):
        print(f"{b_name:<50} {list(b_data.shape)!s:<38} {b_off:>10} {'OK' if ok else 'FAIL'}")
    elif i == 5:
        print(f"  ... ({20 - 10} more bias layers) ...")
    elif i >= 15:
        print(f"{b_name:<50} {list(b_data.shape)!s:<38} {b_off:>10} {'OK' if ok else 'FAIL'}")

# FC layer: fc.weight @ 16085248, fc.bias @ 19412224
print(f"\n{'FC layer':<50} {'[1000][512]→[512][1000]':<38}", end='')

fc_w_name = onnx_w_names[-1]
fc_b_name = onnx_b_names[-1]
fc_w_data = init_map[fc_w_name].flatten()   # [1000*512]
fc_b_data = init_map[fc_b_name].flatten()    # [1000]

fc_w_off = 16085248
fc_b_off = 19412224

fc_w_data_t = fc_w_data.reshape(1000, 512).T.flatten()  # [512][1000]

assert len(fc_w_data_t) == 512000, f"fc weight size: {len(fc_w_data_t)}"
assert len(fc_b_data) == 1000, f"fc bias size: {len(fc_b_data)}"

buffer[fc_w_off:fc_w_off + len(fc_w_data_t)] = fc_w_data_t
buffer[fc_b_off:fc_b_off + len(fc_b_data)] = fc_b_data
print(f"{fc_w_off:>10} OK")
all_ok = all_ok and True

# Save
buffer_path = os.path.join(OUTPUT_DIR, 'v700_weights.bin')
buffer.astype(np.float32).tofile(buffer_path)
nonzero = np.count_nonzero(buffer)
nonzero_bytes = nonzero * 4

print(f"\n{'='*55}")
print(f"Saved: {buffer_path}")
print(f"Filled: {nonzero} floats ({nonzero_bytes/1024/1024:.1f} MB)")
print(f"Total DDR: {BUFFER_SIZE*4/1024/1024:.0f} MB")
print(f"Weight usage: {nonzero_bytes/(BUFFER_SIZE*4)*100:.1f}%")
print(f"All OK: {all_ok}")

# Quick sanity: verify weight loading by comparing a few values
print(f"\n=== Sanity Check ===")
for layer_name, onnx_name in [('conv1', 'model.conv1.weight'), ('fc', 'model.fc.weight')]:
    match = [n for n in onnx_w_names if onnx_name in n]
    if match:
        orig = init_map[match[0]].flatten()
        if layer_name == 'fc':
            loaded = buffer[16085248:16085248+512000]
            ref = orig.reshape(1000, 512).T.flatten()
            max_diff = np.max(np.abs(loaded - ref))
        else:
            # For conv1: need to find its DDR offset
            pass
