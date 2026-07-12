import os
import torch
from spikingjelly.activation_based import neuron, surrogate, layer, functional
import torch.nn as nn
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


checkpoint_path = './mnist_result/checkpoints/best_model.pth'
output_dir = './mnist_result'

checkpoint = torch.load(checkpoint_path, map_location='cpu')
print(f"Loaded checkpoint from epoch {checkpoint['epoch']} with accuracy: {checkpoint['test_acc']:.2f}%")

model = SimpleSNN(T=8, tau=2.0)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

onnx_path = os.path.join(output_dir, 'lif_model.onnx')
mlir_path = os.path.join(output_dir, 'lif_model.mlir')

print('Exporting model...')
functional.reset_net(model)
import_onnx_model(
    model=model,
    input_shape=(1, 1, 28, 28),
    output_path=onnx_path,
    mlir_output_path=mlir_path,
    core_layer=model.net
)
print(f'ONNX model saved to: {onnx_path}')
print(f'MLIR model saved to: {mlir_path}')