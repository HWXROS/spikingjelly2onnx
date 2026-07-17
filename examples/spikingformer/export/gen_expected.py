#!/usr/bin/env python3
"""
Generate T=4 PyTorch reference outputs for the 5 CIFAR-10 test images.

Uses the exact same model preparation as export_official.py:
  restore BN -> load checkpoint-405 -> fuse BN -> eval
Then runs spikingjelly-style multi-step evaluation:
  reset_net -> for t in range(T): out_fr += model(x) -> out_fr / T

Sanity check: with T=1 the outputs must reproduce the existing
expected_output_*.bin generated during the original T=1 validation.

Usage:
  python gen_t4_expected.py --t 4 --images-dir <vitis_ws>/vitis_ws_spikingformer_official/test_images
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import spikingformer_official_singlestep
from fuse_bn import restore_bn_modules, fuse_model
from spikingjelly.activation_based import functional

CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../weights/spikingformer_checkpoint-405.pth.tar")
NUM_CLASSES = 10
INPUT_SIZE = 3 * 32 * 32


def build_model():
    model = spikingformer_official_singlestep()
    model = restore_bn_modules(model)
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model = fuse_model(model)
    model.eval()
    return model


def run_t_steps(model, x, T):
    """spikingjelly convention: mean of per-step frame outputs."""
    functional.reset_net(model)
    out_fr = 0.0
    with torch.no_grad():
        for _ in range(T):
            out_fr = out_fr + model(x)
    return (out_fr / T).squeeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t', type=int, default=4)
    ap.add_argument('--images-dir', required=True)
    ap.add_argument('--num-images', type=int, default=5)
    ap.add_argument('--suffix', default='', help='output suffix, e.g. "_t1check"')
    args = ap.parse_args()

    model = build_model()
    print(f"Model ready. T={args.t}, images dir: {args.images_dir}")

    for idx in range(args.num_images):
        img_path = os.path.join(args.images_dir, f"test_image_{idx}.bin")
        arr = np.fromfile(img_path, dtype=np.float32)
        assert arr.size == INPUT_SIZE, f"{img_path}: {arr.size} != {INPUT_SIZE}"
        x = torch.from_numpy(arr.reshape(1, 3, 32, 32))

        out = run_t_steps(model, x, args.t)
        out_np = out.numpy().astype(np.float32)

        out_path = os.path.join(args.images_dir, f"expected_output_{idx}{args.suffix}.bin")
        out_np.tofile(out_path)
        print(f"  img {idx}: pred={int(out_np.argmax())}  -> {out_path}")
        print(f"          {[round(float(v), 4) for v in out_np]}")


if __name__ == "__main__":
    main()
