#!/usr/bin/env python3
"""Generate PyTorch T-step reference outputs for MaxFormer CIFAR-10."""
import argparse, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../spiking_mlir_main'))
sys.path.insert(0, os.path.dirname(__file__))
from model import Max_Former
from spiking_mlir import auto_fuse_bn
from spikingjelly.activation_based import functional
from torchvision import datasets, transforms
import numpy as np

NUM_CLASSES = 10
CKPT = os.path.join(os.path.dirname(__file__), '../weights/model_best.pth.tar')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t', type=int, default=4)
    ap.add_argument('--num-images', type=int, default=5)
    ap.add_argument('--images-dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.images_dir, exist_ok=True)
    torch.set_num_threads(64)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.2435, 0.2616))
    ])
    test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    model = Max_Former(in_channels=3, num_classes=NUM_CLASSES, embed_dims=384, mlp_ratios=4, depths=4, T=args.t)
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model = auto_fuse_bn(model, inplace=False, verbose=False)
    model.eval()

    for idx in range(args.num_images):
        img, label = test_set[idx]
        img_t = img.unsqueeze(0)
        functional.reset_net(model)
        out = None
        with torch.no_grad():
            for _ in range(args.t):
                o = model(img_t)
                out = o if out is None else out + o
            out = out / args.t
        pred = out.argmax(1).item()
        print(f"Image {idx}: pred={pred}, true={label} {'✓' if pred==label else '✗'}")

        img_np = img.numpy().astype(np.float32)
        img_np.tofile(os.path.join(args.images_dir, f'test_image_{idx}.bin'))
        np.array([label], dtype=np.int32).tofile(os.path.join(args.images_dir, f'label_{idx}.bin'))
        out[0].numpy().astype(np.float32).tofile(os.path.join(args.images_dir, f'expected_output_{idx}.bin'))

if __name__ == '__main__':
    main()
