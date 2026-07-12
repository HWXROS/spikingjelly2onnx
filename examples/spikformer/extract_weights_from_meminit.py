#!/usr/bin/env python3
"""
Extract weight data from mem_init.cpp and generate correct .bin files.
mem_init.cpp uses const_0~76, bins/ uses const_77~153 (offset by 77).

Usage:
    python extract_weights_from_meminit.py --meminit /path/to/mem_init.cpp --outdir /path/to/data/
"""

import re
import struct
import os
import argparse

DEFAULT_OFFSET = 77  # mem_init const_0 -> bins const_77 (fused BN model)

def parse_mem_init(filepath):
    """Parse float const_N[...] = {(float)X, ...}; from mem_init.cpp"""
    arrays = {}
    with open(filepath, 'r') as f:
        content = f.read()
    # Match multiline array definitions
    pattern = r'float (const_\d+(?:\[[^\]]+\])+)\s*=\s*\{(.*?)\};'
    for m in re.finditer(pattern, content, re.DOTALL):
        full_name, values_str = m.groups()
        # Extract just the const_N part
        name = re.match(r'(const_\d+)', full_name).group(1)
        # Parse all float values
        values = re.findall(r'\(float\)([-+]?\d+\.\d+(?:[eE][-+]?\d+)?)', values_str)
        arrays[name] = [float(v) for v in values]
    return arrays

def main():
    parser = argparse.ArgumentParser(description='Extract weights from mem_init.cpp to .bin files')
    parser.add_argument('--meminit', required=True, help='Path to mem_init.cpp')
    parser.add_argument('--outdir', required=True, help='Output directory for .bin files')
    parser.add_argument('--offset', type=int, default=DEFAULT_OFFSET, help=f'Offset for bin filenames (default: {DEFAULT_OFFSET})')
    args = parser.parse_args()
    
    print(f"Parsing {args.meminit}...")
    arrays = parse_mem_init(args.meminit)
    print(f"Found {len(arrays)} arrays")
    
    if not arrays:
        print("ERROR: No arrays found. Check mem_init.cpp format.")
        return 1
    
    os.makedirs(args.outdir, exist_ok=True)
    
    for name, values in sorted(arrays.items(), key=lambda x: int(x[0].split('_')[1])):
        idx = int(name.split('_')[1])
        bin_name = f"const_{idx + args.offset}.bin"
        bin_path = os.path.join(args.outdir, bin_name)
        
        # Write as float32 little-endian
        with open(bin_path, 'wb') as f:
            for v in values:
                f.write(struct.pack('<f', v))
        
        actual_size = os.path.getsize(bin_path)
        expected_size = len(values) * 4
        status = "OK" if actual_size == expected_size else "MISMATCH"
        print(f"  {name} -> {bin_name}: {len(values)} floats, {actual_size} bytes [{status}]")
    
    print(f"\nAll bins written to {args.outdir}")
    return 0

if __name__ == "__main__":
    exit(main())
