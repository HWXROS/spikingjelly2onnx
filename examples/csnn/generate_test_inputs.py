import os
import numpy as np
import torch
from torchvision import datasets, transforms

output_dir = r'e:\HWX\FPGA-SNN\spikingjelly2onnx\csnn_example\test_data'
os.makedirs(output_dir, exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_dataset = datasets.MNIST(
    root=r'e:\HWX\FPGA-SNN\spikingjelly2onnx\csnn_example\data',
    train=False,
    download=True,
    transform=transform
)

NUM_IMAGES = 5
print(f"Generating {NUM_IMAGES} test input images (float32, normalized)...")

for i in range(NUM_IMAGES):
    img, label = test_dataset[i]
    img_np = img.numpy().flatten().astype(np.float32)
    
    bin_path = os.path.join(output_dir, f'input_image_{i}_label{label}.bin')
    img_np.tofile(bin_path)
    print(f"  Saved: {os.path.basename(bin_path)} (label={label}, range=[{img_np.min():.4f}, {img_np.max():.4f}])")

print(f"\nDone! Files saved to: {output_dir}")
