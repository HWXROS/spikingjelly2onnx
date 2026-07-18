#!/usr/bin/env python3
"""
CogniSNN DVS-Gesture 训练脚本（CPU 适配版）
基于 Yongsheng124/CogniSNN ClassificationTask/DVS128Gesture/train.py 改写：
  - device 改为 CPU（本机无 GPU），64 线程
  - 数据集路径指向共享 datasets 目录
  - checkpoint 保存到 ../weights/，训练日志到 ../result/
  - 每轮提升即保存 best_model.pth（可随时拿早期 checkpoint 验证工具链）

用法：python train.py [--epochs 300] [--T 5] [--batch-size 8]
"""
import argparse
import os
import json
import time
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from smodel import Model
from spikingjelly.clock_driven import functional
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

_seed_ = 2020
random.seed(_seed_)
torch.manual_seed(_seed_)
np.random.seed(_seed_)

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(HERE, '../weights')
RESULT_DIR = os.path.join(HERE, '../result')
DATA_DIR = '/home/hwx/HCA/datasets/DVS128Gesture'


def main():
    parser = argparse.ArgumentParser('CogniSNN DVS-Gesture (CPU)')
    parser.add_argument('--T', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--p', type=float, default=0.75)
    parser.add_argument('--c', type=int, default=32)
    parser.add_argument('--graph-mode', type=str, default='ER')
    parser.add_argument('--node-num', type=int, default=5)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--data-dir', type=str, default=DATA_DIR)
    args = parser.parse_args()

    torch.set_num_threads(64)
    device = args.device
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    run_name = f"{args.graph_mode}({args.node_num},{args.p})C{args.c}T{args.T}"
    output_dir = os.path.join(RESULT_DIR, run_name)
    os.makedirs(output_dir, exist_ok=True)

    net = Model(args.node_num, args.p, args.c, args.c, args.graph_mode, output_dir).to(device)

    train_set = DVS128Gesture(root=args.data_dir, train=True, data_type='frame',
                              frames_number=args.T, split_by='number')
    test_set = DVS128Gesture(root=args.data_dir, train=False, data_type='frame',
                             frames_number=args.T, split_by='number')
    print(f"train: {len(train_set)}, test: {len(test_set)}")

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size,
        sampler=torch.utils.data.RandomSampler(train_set),
        num_workers=8, pin_memory=False)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=args.batch_size,
        sampler=torch.utils.data.SequentialSampler(test_set),
        num_workers=8, pin_memory=False)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=args.learning_rate, momentum=0.9)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=64)

    max_test_acc = 0.
    log_path = os.path.join(output_dir, 'train_log.txt')

    def log(msg):
        print(msg, flush=True)
        with open(log_path, 'a') as f:
            f.write(msg + '\n')

    for epoch in range(args.epochs):
        net.train()
        train_loss, train_acc, train_samples = 0., 0., 0
        t0 = time.time()
        for img, label in tqdm(train_loader, desc=f"epoch {epoch + 1}", mininterval=5):
            optimizer.zero_grad()
            img = img.to(device).transpose(0, 1)  # [N,T,C,H,W] -> [T,N,C,H,W]
            label = label.to(device)
            output = net(img)
            loss = loss_fn(output, F.one_hot(label, 11).float())
            loss.backward()
            optimizer.step()
            functional.reset_net(net)
            train_samples += label.numel()
            train_loss += loss.item() * label.numel()
            train_acc += (output.argmax(1) == label).float().sum().item()
        lr_scheduler.step()
        train_loss /= train_samples
        train_acc /= train_samples

        net.eval()
        test_loss, test_acc, test_samples = 0., 0., 0
        with torch.no_grad():
            for frame, label in tqdm(test_loader, desc="eval", mininterval=5):
                frame = frame.to(device).transpose(0, 1)
                label = label.to(device)
                output = net(frame)
                loss = loss_fn(output, F.one_hot(label, 11).float())
                test_loss += loss.item() * label.numel()
                test_acc += (output.argmax(1) == label).float().sum().item()
                test_samples += label.numel()
                functional.reset_net(net)
        test_acc /= test_samples
        test_loss /= test_samples

        marker = ''
        if test_acc > max_test_acc:
            max_test_acc = test_acc
            torch.save(net.state_dict(), os.path.join(WEIGHTS_DIR, 'cognisnn_best.pth'))
            marker = '  <-- saved best'
        log(f"Epoch {epoch + 1}: train_acc={train_acc:.4f} train_loss={train_loss:.4f} "
            f"test_acc={test_acc:.4f} best={max_test_acc:.4f} "
            f"({time.time() - t0:.0f}s){marker}")

    with open(os.path.join(output_dir, 'final_results.json'), 'w') as f:
        json.dump({'max_test_acc': max_test_acc, 'epochs': args.epochs}, f)


if __name__ == '__main__':
    main()
