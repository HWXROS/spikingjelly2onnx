"""
CogniSNN DVS-Gesture Single-Step Version (for spiking_mlir / FHCA export)

基于 Yongsheng124/CogniSNN ClassificationTask/DVS128Gesture/smodel.py 改写：
  - MultiStepParametricLIFNode -> neuron.ParametricLIFNode (activation_based 单步)
  - SeqToANNContainer(Conv+BN) -> nn.Sequential(Conv, BN)（BN 导出前由 auto_fuse_bn 融合）
  - 输入 (N, 2, 128, 128) 单帧，无时间维度（T 循环由外部驱动，输出按 T 步平均）
  - RandomGraph 拓扑用相同种子（2020）构造，与官方训练脚本一致
"""

import random
import numpy as np
import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron

from graph import RandomGraph


def conv3x3(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False),
        nn.BatchNorm2d(out_channels),
        neuron.ParametricLIFNode(init_tau=2.0, detach_reset=True),
    )


class SEWBlock(nn.Module):
    """ResNode: 两个 Conv+BN+PLIF，OR gate 残差连接。"""

    def __init__(self, in_channels, mid_channels):
        super().__init__()
        self.conv1 = conv3x3(in_channels, mid_channels)
        self.conv2 = conv3x3(mid_channels, in_channels)

    def forward(self, x):
        out = self.conv1(x)
        identity = out
        out = self.conv2(out)
        # OR gate: out = 1 - (1-identity)*(1-out)
        out = 1. - ((1. - identity) * (1. - out))
        return out


class Unit(nn.Module):
    def __init__(self, in_channels, mid_channels):
        super().__init__()
        self.sewblock = SEWBlock(in_channels, mid_channels)

    def forward(self, x):
        return self.sewblock(x)


class Pooling_Unit(nn.Module):
    def __init__(self, in_channels, mid_channels):
        super().__init__()
        self.sewblock = SEWBlock(in_channels, mid_channels)
        self.avgp = nn.AvgPool2d(2, 2)

    def forward(self, x):
        return self.avgp(self.sewblock(x))


class Pooling(nn.Module):
    """Tailored pooling: 把 HxH 池化到 output_size（kernel = H // output_size）。"""

    def __init__(self, input_size, output_size):
        super().__init__()
        self.pooling = nn.AvgPool2d(input_size // output_size)

    def forward(self, x):
        return self.pooling(x)


class Pooling_Node(nn.Module):
    """RGA 节点：多入度时按 sigmoid(可训练权重) 加权求和（必要时先做 tailored pooling），
    然后进入 Unit（spatial==1）或 Pooling_Unit。"""

    def __init__(self, in_degree, in_channels, out_channels):
        super().__init__()
        self.in_degree = in_degree
        if len(self.in_degree) > 1:
            self.weights = nn.Parameter(torch.ones(len(self.in_degree)))
        else:
            self.register_buffer('weights', torch.ones(1), persistent=False)
        self.pooling_unit = Pooling_Unit(in_channels, out_channels)
        self.unit = Unit(in_channels, out_channels)

    def forward(self, *input):
        if len(self.in_degree) > 1:
            input = list(input)
            output_size = input[-1].shape[-1]
            for i in range(len(input) - 1):
                H = input[i].shape[-1]
                if H == output_size:
                    continue
                input[i] = Pooling(H, output_size)(input[i])
            x = input[0] * torch.sigmoid(self.weights[0])
            for index in range(1, len(input)):
                x = x + input[index] * torch.sigmoid(self.weights[index])
            if input[0].shape[-1] == 1:
                return self.unit(x)
            return self.pooling_unit(x)
        else:
            if input[0].shape[-1] == 1:
                return self.unit(input[0])
            return self.pooling_unit(input[0])


class RandWire(nn.Module):
    def __init__(self, node_num, p, in_channels, out_channels, graph_mode):
        super().__init__()
        self.node_num = node_num
        graph_node = RandomGraph(node_num, p, graph_mode=graph_mode)
        graph = graph_node.make_graph()
        self.nodes, self.in_edges = graph_node.get_graph_info(graph)
        print(f"[cognisnn] graph {graph_mode}(n={node_num}, p={p}): {self.in_edges}")

        self.module_list = nn.ModuleList(
            [Pooling_Node(self.in_edges[0], in_channels, out_channels)])
        for node in self.nodes:
            if node > 0:
                self.module_list.append(
                    Pooling_Node(self.in_edges[node], out_channels, out_channels))

    def forward(self, x):
        memory = {0: self.module_list[0](x)}
        for node in range(1, len(self.nodes)):
            if len(self.in_edges[node]) > 1:
                out = self.module_list[node](
                    *[memory[v] for v in self.in_edges[node]])
            else:
                out = self.module_list[node](memory[self.in_edges[node][0]])
            memory[node] = out
        return memory[self.node_num + 1]


class Model(nn.Module):
    def __init__(self, node_num, p, in_channels, out_channels, graph_mode, num_classes=11):
        super().__init__()
        self.num_classes = num_classes
        self.conv1 = nn.Sequential(
            nn.Conv2d(2, out_channels, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
            neuron.ParametricLIFNode(init_tau=2.0, detach_reset=True),
        )
        self.randwire = RandWire(node_num, p, in_channels, out_channels, graph_mode)
        self.flatten = nn.Flatten(1)
        self.classifier = nn.Linear(out_channels, num_classes, bias=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.randwire(out)
        out = self.flatten(out)
        out = self.classifier(out)
        return out


def cognisnn_dvsgesture_singlestep(node_num=5, p=0.75, c=32, graph_mode='ER', seed=2020):
    """构造与官方训练脚本相同拓扑的单步 CogniSNN（seed 复现 graph 与初始化）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return Model(node_num, p, c, c, graph_mode)


if __name__ == '__main__':
    net = cognisnn_dvsgesture_singlestep()
    x = torch.randn(1, 2, 128, 128)
    with torch.no_grad():
        y = net(x)
    print(f"input {tuple(x.shape)} -> output {tuple(y.shape)}")
    print(f"params: {sum(p.numel() for p in net.parameters()):,}")
