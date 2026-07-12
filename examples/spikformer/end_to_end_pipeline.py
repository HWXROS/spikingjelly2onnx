#!/usr/bin/env python3
"""
End-to-end pipeline: PyTorch checkpoint → ONNX/MLIR → FHCA compile → weights → C-Sim
Usage:
    python end_to_end_pipeline.py --checkpoint ./result/spikformer_cifar10_best.pth \
        --outdir ../../FastHCA/gen-mlir2hls/spikformer_cifar10_e2e
"""

import torch
import torch.nn as nn
import sys
import os
import argparse
import subprocess
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../spiking_mlir_main/spiking_mlir/src'))

from spiking_mlir import import_onnx_model
from spikformer_cifar10_singlestep import SpikformerCIFAR10
from fuse_bn import fuse_model

BUILD_DIR = '/home/hwx/HCA/FPGA-SNN/FastHCA/build'
VITIS_WS = '/home/hwx/HCA/FPGA-SNN/vistis_ws/vitis_ws_spikformer_cifar10'

def run_cmd(cmd, cwd=None):
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR: {result.stderr}")
        return False
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='PyTorch checkpoint path')
    parser.add_argument('--outdir', required=True, help='Output directory for compilation')
    args = parser.parse_args()
    
    os.makedirs(args.outdir, exist_ok=True)
    
    print("=" * 60)
    print("Step 1: Load and fuse model")
    print("=" * 60)
    model = SpikformerCIFAR10()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    model.eval()
    model = fuse_model(model)
    model.eval()
    print(f"  Loaded from {args.checkpoint}")
    
    print("\n" + "=" * 60)
    print("Step 2: Export ONNX + MLIR")
    print("=" * 60)
    onnx_path = os.path.join(args.outdir, 'model.onnx')
    mlir_path = os.path.join(args.outdir, 'model.mlir')
    import_onnx_model(model=model, input_shape=(1, 3, 32, 32),
                      output_path=onnx_path, mlir_output_path=mlir_path)
    
    print("\n" + "=" * 60)
    print("Step 3: FHCA compile")
    print("=" * 60)
    
    # torchonnx2torch
    torch_mlir = os.path.join(args.outdir, 'torchonnx2torch.mlir')
    if not run_cmd(f'{BUILD_DIR}/torch-mlir-opt -convert-torch-onnx-to-torch {mlir_path} -o {torch_mlir}'):
        return 1
    
    # preprocess
    linalg_mlir = os.path.join(args.outdir, 'torch2linalg.mlir')
    if not run_cmd(f'{BUILD_DIR}/hca-opt --hcaflow-pytorch-preprocess {torch_mlir} -o {linalg_mlir}'):
        return 1
    
    # gen-arch
    arch_mlir = os.path.join(args.outdir, '5.mlir')
    if not run_cmd(f'{BUILD_DIR}/hca-opt --hcaflow-pytorch-gen-arch {linalg_mlir} -o {arch_mlir}'):
        return 1
    
    # translate (must run in output dir for gen/ to be created)
    hls_cpp = os.path.join(args.outdir, 'hls.cpp')
    if not run_cmd(f'{BUILD_DIR}/hca-translate --hca-emit-hlsarch 5.mlir -o hls.cpp', cwd=args.outdir):
        return 1
    
    print("\n" + "=" * 60)
    print("Step 4: Extract weights")
    print("=" * 60)
    meminit = os.path.join(args.outdir, 'gen/host/mem_init.cpp')
    if not os.path.exists(meminit):
        print(f"  ERROR: {meminit} not found")
        return 1
    
    data_dir = os.path.join(VITIS_WS, 'data')
    extract_script = os.path.join(os.path.dirname(__file__), 'extract_weights_from_meminit.py')
    if not run_cmd(f'python3 {extract_script} --meminit {meminit} --outdir {data_dir} --offset 77'):
        return 1
    
    print("\n" + "=" * 60)
    print("Step 5: Copy hls.cpp to Vitis workspace")
    print("=" * 60)
    shutil.copy(hls_cpp, os.path.join(VITIS_WS, 'hls.cpp'))
    print(f"  Copied to {VITIS_WS}/hls.cpp")
    
    print("\n" + "=" * 60)
    print("Done! Next step: run C-Simulation")
    print(f"  cd {VITIS_WS} && ./run_csim.sh")
    print("=" * 60)
    return 0

if __name__ == "__main__":
    exit(main())
