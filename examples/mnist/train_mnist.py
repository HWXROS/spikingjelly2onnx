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


class SimpleSNN(nn.Module):
    def __init__(self, T: int, tau: float = 2.0):
        super().__init__()
        self.T = T
        self.net = nn.Sequential(
            layer.Flatten(),
            layer.Linear(28 * 28, 10, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan()),
        )
        functional.set_step_mode(self, step_mode='m')

    def forward(self, x: torch.Tensor):
        x_seq = x.unsqueeze(0).repeat(self.T, 1, 1, 1, 1)
        x_seq = self.net(x_seq)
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
        label_onehot = F.one_hot(target, 10).float()

        optimizer.zero_grad()
        out_fr = model(data)
        loss = criterion(out_fr, label_onehot)
        loss.backward()
        optimizer.step()

        functional.reset_net(model)

        total_loss += loss.item() * target.numel()
        correct += (out_fr.argmax(1) == target).float().sum().item()
        total += target.numel()

        if batch_idx % 100 == 0:
            print(f'Epoch: {epoch} [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f} Acc: {100*correct/total:.2f}%')

    functional.reset_net(model)
    avg_loss = total_loss / total
    accuracy = 100 * correct / total
    elapsed = time.time() - start_time
    return avg_loss, accuracy, elapsed


def test(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            label_onehot = F.one_hot(target, 10).float()

            output = model(data)
            loss = criterion(output, label_onehot)

            functional.reset_net(model)

            total_loss += loss.item() * target.numel()
            correct += (output.argmax(1) == target).float().sum().item()
            total += target.numel()

    functional.reset_net(model)
    avg_loss = total_loss / total
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description='Simple LIF SNN for MNIST')
    parser.add_argument('--T', type=int, default=8, help='Time steps')
    parser.add_argument('--tau', type=float, default=2.0, help='LIF tau')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--data-path', type=str, default='./mnist_data', help='Data path')
    parser.add_argument('--result-path', type=str, default='./mnist_result', help='Result path')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    args = parser.parse_args()

    os.makedirs(args.result_path, exist_ok=True)
    os.makedirs(os.path.join(args.result_path, 'checkpoints'), exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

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

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = SimpleSNN(T=args.T, tau=args.tau)
    model = model.to(device)
    print(f'Model structure:\n{model}')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    writer = SummaryWriter(os.path.join(args.result_path, 'logs'))

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f'\n=== Epoch {epoch}/{args.epochs} ===')
        train_loss, train_acc, train_time = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, writer)
        print(f'Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%, Time: {train_time:.2f}s')

        test_loss, test_acc = test(model, test_loader, criterion, device)
        print(f'Test  - Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%')

        writer.add_scalar('Train/Loss', train_loss, epoch)
        writer.add_scalar('Train/Accuracy', train_acc, epoch)
        writer.add_scalar('Test/Loss', test_loss, epoch)
        writer.add_scalar('Test/Accuracy', test_acc, epoch)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, os.path.join(args.result_path, 'checkpoints', 'best_model.pth'))
            print(f'Best model saved with accuracy: {best_acc:.2f}%')

    print(f'\nTraining completed! Best accuracy: {best_acc:.2f}%')
    writer.close()
    return best_acc


if __name__ == '__main__':
    main()