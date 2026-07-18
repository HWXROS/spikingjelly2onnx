#!/usr/bin/env python3
"""
生成 CogniSNN 的 C-Sim 测试数据：从 DVS-Gesture 测试集取 N 个样本，
保存 test_image_<i>.bin（float32，2*128*128 单帧）、label_<i>.bin（int32）、
以及 PyTorch T 步平均的 expected_output_<i>.bin（float32[11]）。

用法: python gen_test_data.py --t 5 --num-images 2 \
        --images-dir ../../../../vitis_ws/vitis_ws_cognisnn/test_images
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../spiking_mlir_main'))

from model import cognisnn_dvsgesture_singlestep
from spiking_mlir import auto_fuse_bn
from spikingjelly.activation_based import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, '../weights/cognisnn_best.pth')
DATA_DIR = '/home/hwx/HCA/datasets/DVS128Gesture'
NUM_CLASSES = 11


def build_model():
    model = cognisnn_dvsgesture_singlestep()
    if os.path.exists(CKPT):
        state = torch.load(CKPT, map_location='cpu', weights_only=False)
        model.load_state_dict(state, strict=False)
        print(f"Checkpoint: {CKPT}")
    else:
        print(f"WARNING: {CKPT} 不存在，使用随机权重（仅验证工具链）")
    model = auto_fuse_bn(model, inplace=False, verbose=False)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t', type=int, default=5)
    ap.add_argument('--num-images', type=int, default=2)
    ap.add_argument('--images-dir', required=True)
    args = ap.parse_args()

    os.makedirs(args.images_dir, exist_ok=True)
    torch.set_num_threads(64)

    test_set = DVS128Gesture(root=DATA_DIR, train=False, data_type='frame',
                             frames_number=args.t, split_by='number')
    model = build_model()

    for idx in range(args.num_images):
        frames, label = test_set[idx]          # frames: (T, 2, 128, 128)
        frames = torch.from_numpy(np.asarray(frames, dtype=np.float32))

        # PyTorch 参考：reset_net + T 步循环，输出取平均（spikingjelly 惯例）
        functional.reset_net(model)
        acc = 0.0
        with torch.no_grad():
            for t in range(args.t):
                acc = acc + model(frames[t:t + 1])
        ref = (acc / args.t).squeeze(0).numpy().astype(np.float32)

        # 单帧输入给 C-Sim：TB 每步重载同一帧（与训练时的逐步编码近似；
        # 注意：DVS 每步帧不同，这里 test_image 保存全部 T 帧拼接，
        # TB 按步读取第 t 帧）
        frames.numpy().astype(np.float32).tofile(
            os.path.join(args.images_dir, f'test_image_{idx}.bin'))
        np.asarray([label], dtype=np.int32).tofile(
            os.path.join(args.images_dir, f'label_{idx}.bin'))
        ref.tofile(os.path.join(args.images_dir, f'expected_output_{idx}.bin'))
        print(f"  sample {idx}: label={label} pred={ref.argmax()} ref[0..3]={ref[:4].round(3)}")


if __name__ == '__main__':
    main()
