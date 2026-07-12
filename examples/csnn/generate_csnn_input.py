"""
Generate test input bin files from MNIST dataset for HLS simulation.
Uses the same preprocessing as training: Normalize((0.1307,), (0.3081,))
"""

import os
import numpy as np
import torch
from torchvision import datasets, transforms
import struct

def generate_test_inputs(
    data_path='./data',
    output_dir='./test_data',
    num_samples=10,
    seed=42
):
    """
    Generate test input bin files from MNIST dataset.
    
    Args:
        data_path: Path to MNIST dataset
        output_dir: Output directory for bin files
        num_samples: Number of test samples to generate
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    os.makedirs(output_dir, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST(
        root=data_path,
        train=False,
        download=True,
        transform=transform
    )
    
    print(f"Loaded MNIST test dataset with {len(test_dataset)} samples")
    
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)
    
    all_images = []
    all_labels = []
    
    for i, idx in enumerate(indices):
        image, label = test_dataset[idx]
        
        image_np = image.numpy().flatten()
        
        all_images.append(image_np)
        all_labels.append(label)
        
        image_file = os.path.join(output_dir, f'input_image_{i}_label_{label}.bin')
        image_np.astype(np.float32).tofile(image_file)
        
        txt_file = os.path.join(output_dir, f'input_image_{i}_label_{label}.txt')
        np.savetxt(txt_file, image_np, fmt='%.8f')
        
        print(f"Sample {i}: Label={label}, saved to {image_file}")
    
    all_images_np = np.array(all_images, dtype=np.float32)
    all_labels_np = np.array(all_labels, dtype=np.int32)
    
    combined_file = os.path.join(output_dir, 'input_images_combined.bin')
    all_images_np.tofile(combined_file)
    
    labels_file = os.path.join(output_dir, 'labels.bin')
    all_labels_np.tofile(labels_file)
    
    info_file = os.path.join(output_dir, 'info.txt')
    with open(info_file, 'w') as f:
        f.write(f"num_samples: {num_samples}\n")
        f.write(f"image_shape: 1, 1, 28, 28\n")
        f.write(f"image_size: 784\n")
        f.write(f"preprocessing: Normalize(mean=0.1307, std=0.3081)\n")
        f.write(f"labels: {all_labels_np.tolist()}\n")
    
    print(f"\nGenerated files:")
    print(f"  - Individual images: input_image_X_label_Y.bin/txt")
    print(f"  - Combined images: input_images_combined.bin")
    print(f"  - Labels: labels.bin")
    print(f"  - Info: info.txt")
    print(f"\nTotal samples: {num_samples}")
    print(f"Image size: 784 floats (28x28)")
    print(f"Combined file size: {all_images_np.nbytes} bytes")
    
    return all_images_np, all_labels_np


def generate_single_test_image(
    data_path='./data',
    output_dir='./test_data',
    image_index=0
):
    """
    Generate a single test image for quick testing.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST(
        root=data_path,
        train=False,
        download=True,
        transform=transform
    )
    
    image, label = test_dataset[image_index]
    image_np = image.numpy().flatten().astype(np.float32)
    
    os.makedirs(output_dir, exist_ok=True)
    
    bin_file = os.path.join(output_dir, 'input_image.bin')
    image_np.tofile(bin_file)
    
    txt_file = os.path.join(output_dir, 'input_image.txt')
    np.savetxt(txt_file, image_np, fmt='%.8f')
    
    print(f"Generated single test image:")
    print(f"  Label: {label}")
    print(f"  Shape: {image.shape}")
    print(f"  Bin file: {bin_file}")
    print(f"  Txt file: {txt_file}")
    print(f"  Value range: [{image_np.min():.4f}, {image_np.max():.4f}]")
    
    return image_np, label


def generate_golden_output(
    model_path,
    input_image,
    output_dir='./test_data'
):
    """
    Generate golden output using PyTorch model for verification.
    """
    import torch
    from train import CSNN
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model = CSNN(T=4, channels=32)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    input_tensor = torch.from_numpy(input_image).reshape(1, 1, 28, 28)
    
    with torch.no_grad():
        output = model(input_tensor)
        pred = output.argmax(dim=1).item()
    
    output_np = output.numpy().flatten().astype(np.float32)
    
    golden_file = os.path.join(output_dir, 'golden_output.bin')
    output_np.tofile(golden_file)
    
    golden_txt = os.path.join(output_dir, 'golden_output.txt')
    np.savetxt(golden_txt, output_np, fmt='%.8f')
    
    print(f"Generated golden output:")
    print(f"  Predicted class: {pred}")
    print(f"  Output shape: {output_np.shape}")
    print(f"  Output values: {output_np}")
    
    return output_np, pred


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate test input bin files for HLS simulation')
    parser.add_argument('--data-path', type=str, default='./data', help='Path to MNIST dataset')
    parser.add_argument('--output-dir', type=str, default='./test_data', help='Output directory')
    parser.add_argument('--num-samples', type=int, default=10, help='Number of test samples')
    parser.add_argument('--single', action='store_true', help='Generate single test image only')
    parser.add_argument('--golden', type=str, default=None, help='Model path for golden output')
    args = parser.parse_args()
    
    if args.single:
        image, label = generate_single_test_image(
            data_path=args.data_path,
            output_dir=args.output_dir
        )
        
        if args.golden:
            generate_golden_output(args.golden, image, args.output_dir)
    else:
        generate_test_inputs(
            data_path=args.data_path,
            output_dir=args.output_dir,
            num_samples=args.num_samples
        )
