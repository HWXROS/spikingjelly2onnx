import os
import torch
from torchvision import datasets, transforms

output_dir = r'e:\HWX\FPGA-SNN\spikingjelly2onnx\mnist_example\mnist_result'
os.makedirs(output_dir, exist_ok=True)

print("Loading MNIST test dataset...")
transform = transforms.Compose([transforms.ToTensor()])
test_dataset = datasets.MNIST(
    root=r'e:\HWX\FPGA-SNN\spikingjelly2onnx\mnist_example\mnist_data',
    train=False,
    download=True,
    transform=transform
)

print(f"Dataset size: {len(test_dataset)}")
print(f"Generating 5 test input images...")

for i in range(5):
    img, label = test_dataset[i]
    img_np = (img.numpy() * 255).astype('uint8')
    
    bin_path = os.path.join(output_dir, f'input_image_{i}_label{label}.bin')
    img_np.tofile(bin_path)
    print(f"  Saved: {os.path.basename(bin_path)} (label={label}, shape={img_np.shape})")

print("\nDone!")