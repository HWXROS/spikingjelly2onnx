import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from spikingjelly.activation_based import neuron, surrogate, layer, functional
from torch.utils.tensorboard import SummaryWriter
import argparse
from spiking_mlir import import_onnx_model


class CSNN(nn.Module):
    def __init__(self, T: int, channels: int, use_cupy=False):
        super().__init__()
        self.T = T

        self.conv_fc = nn.Sequential(
            layer.Conv2d(1, channels, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(channels),
            neuron.IFNode(surrogate_function=surrogate.ATan()),
            layer.MaxPool2d(2, 2),

            layer.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(channels),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan()),
            layer.MaxPool2d(2, 2),

            layer.Flatten(),
            layer.Linear(channels * 7 * 7, channels * 4 * 4, bias=False),
            neuron.ParametricLIFNode(init_tau=2.0, surrogate_function=surrogate.ATan()),

            layer.Linear(channels * 4 * 4, 10, bias=False),
            neuron.IFNode(surrogate_function=surrogate.ATan()),
        )
        functional.set_step_mode(self, step_mode='m')

    def forward(self, x: torch.Tensor):
        x_seq = x.unsqueeze(0).repeat(self.T, 1, 1, 1, 1)
        x_seq = self.conv_fc(x_seq)
        fr = x_seq.mean(0)
        return fr


def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, writer=None):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    start_time = time.time()

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        functional.reset_net(model)

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

        if batch_idx % 100 == 0:
            print(f'Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] '
                  f'Loss: {loss.item():.6f} Acc: {100. * correct / total:.2f}%')

    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / len(train_loader.dataset)
    elapsed = time.time() - start_time

    if writer is not None:
        writer.add_scalar('Train/Loss', avg_loss, epoch)
        writer.add_scalar('Train/Accuracy', accuracy, epoch)

    return avg_loss, accuracy, elapsed


def test(model, test_loader, criterion, device, epoch, writer=None):
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            functional.reset_net(model)

    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / len(test_loader.dataset)

    if writer is not None:
        writer.add_scalar('Test/Loss', avg_loss, epoch)
        writer.add_scalar('Test/Accuracy', accuracy, epoch)

    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description='CSNN Training with Mixed Neuron Types')
    parser.add_argument('--T', type=int, default=4, help='Time steps')
    parser.add_argument('--channels', type=int, default=32, help='Channel number')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--data-path', type=str, default='./data', help='Data path')
    parser.add_argument('--result-path', type=str, default='./result', help='Result path')
    parser.add_argument('--weights-path', type=str, default='./weights', help='Weights path')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--export', action='store_true', help='Export model to ONNX and MLIR after training')
    parser.add_argument('--onnx-path', type=str, default=None, help='ONNX export path')
    parser.add_argument('--mlir-path', type=str, default=None, help='MLIR export path')
    args = parser.parse_args()

    # 创建结果目录
    os.makedirs(args.result_path, exist_ok=True)
    os.makedirs(args.weights_path, exist_ok=True)

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载MNIST数据集
    train_dataset = datasets.MNIST(
        root=args.data_path,
        train=True,
        download=True,
        transform=transform
    )
    test_dataset = datasets.MNIST(
        root=args.data_path,
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 创建模型
    model = CSNN(T=args.T, channels=args.channels)
    model = model.to(device)
    print(f'Model structure:\n{model}')

    # 优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    # TensorBoard
    writer = SummaryWriter(os.path.join(args.result_path, 'logs'))

    # 训练循环
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f'\n=== Epoch {epoch}/{args.epochs} ===')

        train_loss, train_acc, train_time = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, writer
        )
        print(f'Train - Loss: {train_loss:.6f}, Acc: {train_acc:.2f}%, Time: {train_time:.2f}s')

        test_loss, test_acc = test(model, test_loader, criterion, device, epoch, writer)
        print(f'Test  - Loss: {test_loss:.6f}, Acc: {test_acc:.2f}%')

        scheduler.step()

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, os.path.join(args.weights_path, 'best_model.pth'))
            print(f'Best model saved with accuracy: {best_acc:.2f}%')

        # 定期保存检查点
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, os.path.join(args.weights_path, f'checkpoint_epoch_{epoch}.pth'))

    print(f'\nTraining completed! Best accuracy: {best_acc:.2f}%')

    if args.export:
        onnx_path = args.onnx_path if args.onnx_path else os.path.join(args.result_path, 'csnn_model.onnx')
        mlir_path = args.mlir_path if args.mlir_path else os.path.join(args.result_path, 'csnn_model.mlir')
        print(f'\nExporting model to ONNX and MLIR...')
        model.eval()
        functional.reset_net(model)
        import_onnx_model(
            model=model,
            input_shape=(1, 1, 28, 28),
            output_path=onnx_path,
            mlir_output_path=mlir_path,
            core_layer=model.conv_fc
        )
        print(f'ONNX model saved to: {onnx_path}')
        print(f'MLIR model saved to: {mlir_path}')

    writer.close()


if __name__ == '__main__':
    main()
