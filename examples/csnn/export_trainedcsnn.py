import os
import torch
from spikingjelly.activation_based import neuron, surrogate, layer, functional
import torch.nn as nn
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

checkpoint_path = './result/checkpoints/best_model.pth'
output_dir = './result'

checkpoint = torch.load(checkpoint_path, map_location='cpu')
print(f"Loaded checkpoint from epoch {checkpoint['epoch']} with accuracy: {checkpoint['test_acc']:.2f}%")

model = CSNN(T=4, channels=32)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

onnx_path = os.path.join(output_dir, 'csnn_model.onnx')
mlir_path = os.path.join(output_dir, 'csnn_model.mlir')

print('Exporting model...')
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