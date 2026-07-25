"""
Single-step QKFormer (CIFAR-100) for FHCA ONNX/MLIR export.

Adapted from the official multi-step model:
  /home/hwx/HCA/QKformer/QKFormer-master/cifar100/model.py

Differences vs. the official version:
  - forward() takes (B, 3, 32, 32) directly (no unsqueeze/repeat over T,
    no mean over time); returns (B, num_classes).
  - All sub-modules operate on 4-D (B, C, H, W) tensors instead of
    5-D (T, B, C, H, W); the flatten(0, 1)/reshape(T, B, ...) juggling
    is removed.
  - forward_features() ends with x.flatten(2).mean(2) (the single-step
    counterpart of the official x.flatten(3).mean(3)).
  - MultiStepLIFNode is monkeypatched to backend='torch' so the model
    runs on CPU (the official code hardcodes backend='cupy', which
    requires a GPU). spiking_mlir.replace_layers_recursive() replaces
    every MultiStepLIFNode with a single-step HcaSnn_lifnode_op wrapper
    at export time (same handling as the verified maxformer export).

Module/attribute names are kept identical to the official model so the
official fp32 checkpoint loads with strict=True.
"""

import torch
import torch.nn as nn

from spikingjelly.clock_driven import neuron as cd_neuron
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

# ---------------------------------------------------------------------------
# Monkeypatch: force MultiStepLIFNode to the pure-PyTorch 'torch' backend.
# The official model hardcodes backend='cupy', which cannot run without CUDA.
# ---------------------------------------------------------------------------
_orig_ms_lif_init = cd_neuron.MultiStepLIFNode.__init__


def _ms_lif_init_torch(self, *args, **kwargs):
    kwargs['backend'] = 'torch'
    _orig_ms_lif_init(self, *args, **kwargs)


cd_neuron.MultiStepLIFNode.__init__ = _ms_lif_init_torch

try:
    from timm.models.layers import to_2tuple, trunc_normal_
except Exception:  # timm layout changed; fall back to local equivalents
    def to_2tuple(x):
        return (x, x)

    def trunc_normal_(tensor, std=.02):
        return nn.init.trunc_normal_(tensor, std=std)

__all__ = ['QKFormer', 'spiking_transformer']


class Token_QK_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads

        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

    def forward(self, x):
        # single-step: x is (B, C, H, W)
        B, C, H, W = x.shape

        x = x.flatten(2)  # (B, C, N), N = H * W
        N = H * W

        q_conv_out = self.q_conv(x)
        q_conv_out = self.q_bn(q_conv_out)
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.unsqueeze(1).reshape(B, self.num_heads, C // self.num_heads, N)

        k_conv_out = self.k_conv(x)
        k_conv_out = self.k_bn(k_conv_out)
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.unsqueeze(1).reshape(B, self.num_heads, C // self.num_heads, N)

        q = torch.sum(q, dim=2, keepdim=True)  # (B, heads, 1, N)
        attn = self.attn_lif(q)
        x = torch.mul(attn, k)  # (B, heads, C//heads, N)

        x = x.flatten(1, 2)  # (B, C, N)
        x = self.proj_bn(self.proj_conv(x)).reshape(B, C, H, W)
        x = self.proj_lif(x)

        return x


class Spiking_Self_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = 0.125
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.qkv_mp = nn.MaxPool1d(4)

    def forward(self, x):
        # single-step: x is (B, C, H, W)
        B, C, H, W = x.shape

        x = x.flatten(2)  # (B, C, N)
        N = H * W

        q_conv_out = self.q_conv(x)
        q_conv_out = self.q_bn(q_conv_out).contiguous()
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

        k_conv_out = self.k_conv(x)
        k_conv_out = self.k_bn(k_conv_out).contiguous()
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.transpose(-1, -2).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

        v_conv_out = self.v_conv(x)
        v_conv_out = self.v_bn(v_conv_out).contiguous()
        v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

        x = k.transpose(-2, -1) @ v
        x = (q @ x) * self.scale

        x = x.transpose(2, 3).reshape(B, C, N).contiguous()
        x = self.attn_lif(x)
        x = self.proj_lif(self.proj_bn(self.proj_conv(x))).reshape(B, C, H, W)

        return x


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.mlp1_conv = nn.Conv2d(in_features, hidden_features, kernel_size=1, stride=1)
        self.mlp1_bn = nn.BatchNorm2d(hidden_features)
        self.mlp1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.mlp2_conv = nn.Conv2d(hidden_features, out_features, kernel_size=1, stride=1)
        self.mlp2_bn = nn.BatchNorm2d(out_features)
        self.mlp2_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        # single-step: x is (B, C, H, W)
        x = self.mlp1_conv(x)
        x = self.mlp1_bn(x)
        x = self.mlp1_lif(x)

        x = self.mlp2_conv(x)
        x = self.mlp2_bn(x)
        x = self.mlp2_lif(x)

        return x


class TokenSpikingTransformer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.tssa = Token_QK_Attention(dim, num_heads)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        x = x + self.tssa(x)
        x = x + self.mlp(x)
        return x


class SpikingTransformer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.ssa = Spiking_Self_Attention(dim, num_heads)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        x = x + self.ssa(x)
        x = x + self.mlp(x)
        return x


class PatchEmbedInit(nn.Module):
    def __init__(self, img_size_h=128, img_size_w=128, patch_size=4, in_channels=2, embed_dims=256):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.C = in_channels
        self.H, self.W = self.image_size[0] // patch_size[0], self.image_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj_conv = nn.Conv2d(in_channels, embed_dims // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(embed_dims // 2)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj1_conv = nn.Conv2d(embed_dims // 2, embed_dims // 1, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj1_bn = nn.BatchNorm2d(embed_dims // 1)
        self.proj1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj_res_conv = nn.Conv2d(embed_dims // 2, embed_dims // 1, kernel_size=1, stride=1, padding=0, bias=False)
        self.proj_res_bn = nn.BatchNorm2d(embed_dims)
        self.proj_res_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

    def forward(self, x):
        # single-step: x is (B, C, H, W)
        x = self.proj_conv(x)
        x = self.proj_bn(x)
        x = self.proj_lif(x)

        x_feat = x
        x = self.proj1_conv(x)
        x = self.proj1_bn(x)
        x = self.proj1_lif(x)

        x_feat = self.proj_res_conv(x_feat)
        x_feat = self.proj_res_bn(x_feat).contiguous()
        x_feat = self.proj_res_lif(x_feat)

        x = x + x_feat  # shortcut

        return x


class PatchEmbeddingStage(nn.Module):
    def __init__(self, img_size_h=128, img_size_w=128, patch_size=4, in_channels=2, embed_dims=256):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.C = in_channels
        self.H, self.W = self.image_size[0] // patch_size[0], self.image_size[1] // patch_size[1]
        self.num_patches = self.H * self.W

        self.proj3_conv = nn.Conv2d(embed_dims // 2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj3_bn = nn.BatchNorm2d(embed_dims)
        self.proj3_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj4_conv = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj4_bn = nn.BatchNorm2d(embed_dims)
        self.proj4_maxpool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj4_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.proj_res_conv = nn.Conv2d(embed_dims // 2, embed_dims, kernel_size=1, stride=2, padding=0, bias=False)
        self.proj_res_bn = nn.BatchNorm2d(embed_dims)
        self.proj_res_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

    def forward(self, x):
        # single-step: x is (B, C, H, W)
        B, C, H, W = x.shape
        x_feat = x

        x = self.proj3_conv(x)
        x = self.proj3_bn(x).contiguous()
        x = self.proj3_lif(x)

        x = self.proj4_conv(x)
        x = self.proj4_bn(x)
        x = self.proj4_maxpool(x)
        x = self.proj4_lif(x)

        x_feat = self.proj_res_conv(x_feat)
        x_feat = self.proj_res_bn(x_feat).contiguous()
        x_feat = self.proj_res_lif(x_feat)

        x = x + x_feat  # shortcut

        return x


class spiking_transformer(nn.Module):
    """Single-step QKFormer. Input (B, 3, 32, 32) -> output (B, num_classes)."""

    def __init__(self,
                 img_size_h=128, img_size_w=128, patch_size=16, in_channels=2, num_classes=11,
                 embed_dims=[64, 128, 256], num_heads=[8, 8, 8], mlp_ratios=[4, 4, 4], qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[6, 8, 6], sr_ratios=[8, 4, 2], T=4, pretrained_cfg=None,
                 ):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.T = T
        num_heads = [8, 8, 8]
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]  # stochastic depth decay rule

        patch_embed1 = PatchEmbedInit(img_size_h=img_size_h,
                                      img_size_w=img_size_w,
                                      patch_size=patch_size,
                                      in_channels=in_channels,
                                      embed_dims=embed_dims // 4)

        # stage1: QKFormers
        stage1 = nn.ModuleList([TokenSpikingTransformer(
            dim=embed_dims // 4, num_heads=num_heads[0], mlp_ratio=mlp_ratios, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
            norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(1)])

        patch_embed2 = PatchEmbeddingStage(img_size_h=img_size_h,
                                           img_size_w=img_size_w,
                                           patch_size=patch_size,
                                           in_channels=in_channels,
                                           embed_dims=embed_dims // 2)

        stage2 = nn.ModuleList([TokenSpikingTransformer(
            dim=embed_dims // 2, num_heads=num_heads[1], mlp_ratio=mlp_ratios, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
            norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(1)])

        patch_embed3 = PatchEmbeddingStage(img_size_h=img_size_h,
                                           img_size_w=img_size_w,
                                           patch_size=patch_size,
                                           in_channels=in_channels,
                                           embed_dims=embed_dims)

        stage3 = nn.ModuleList([SpikingTransformer(
            dim=embed_dims, num_heads=num_heads[2], mlp_ratio=mlp_ratios, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
            norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(depths - 2)])

        setattr(self, "patch_embed1", patch_embed1)
        setattr(self, "patch_embed2", patch_embed2)
        setattr(self, "patch_embed3", patch_embed3)
        setattr(self, "stage1", stage1)
        setattr(self, "stage2", stage2)
        setattr(self, "stage3", stage3)

        # classification head
        self.head = nn.Linear(embed_dims, num_classes) if num_classes > 0 else nn.Identity()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        stage1 = getattr(self, "stage1")
        patch_embed1 = getattr(self, "patch_embed1")
        stage2 = getattr(self, "stage2")
        patch_embed2 = getattr(self, "patch_embed2")
        stage3 = getattr(self, "stage3")
        patch_embed3 = getattr(self, "patch_embed3")

        x = patch_embed1(x)
        for blk in stage1:
            x = blk(x)

        x = patch_embed2(x)
        for blk in stage2:
            x = blk(x)

        x = patch_embed3(x)
        for blk in stage3:
            x = blk(x)

        # multi-step counterpart: x.flatten(3).mean(3) on (T, B, C, H, W)
        return x.flatten(2).mean(2)  # (B, C)

    def forward(self, x):
        # single-step: (B, 3, 32, 32) -> (B, num_classes)
        x = self.forward_features(x)
        x = self.head(x)
        return x


def QKFormer(pretrained=False, **kwargs):
    """Direct constructor (bypasses the deprecated timm model registry)."""
    model = spiking_transformer(**kwargs)
    return model


def qkformer_cifar100_singlestep():
    """QKFormer CIFAR-100 config: 4-384, T=4 (single-step forward)."""
    return QKFormer(
        img_size_h=32, img_size_w=32,
        patch_size=4, embed_dims=384, num_heads=8, mlp_ratios=4,
        in_channels=3, num_classes=100, qkv_bias=False,
        depths=4, sr_ratios=1, T=4,
    )


if __name__ == '__main__':
    model = qkformer_cifar100_singlestep()
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    print('output:', y.shape)
    print('params:', sum(p.numel() for p in model.parameters()))
