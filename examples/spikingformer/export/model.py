"""
Spikingformer CIFAR-10 Single-Step Version (Official)
Adapted from github-spikingformer/Spikingformer-master/cifar10/model.py
Modified for spiking_mlir / FHCA toolchain compatibility:
  - MultiStepLIFNode -> neuron.LIFNode (single-step, activation_based API)
  - Removed time-dimension (T) flatten/reshape/permute
  - Input: (B, C, H, W) single frame, no temporal repeat
  - Keeps original Conv2d 1x1 and Conv1d 1x1 structure (Scheme A)
"""

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron
from functools import partial

__all__ = ['spikingformer_official_singlestep']


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.mlp1_lif = neuron.LIFNode(tau=2.0, detach_reset=True)
        self.mlp1_conv = nn.Conv2d(in_features, hidden_features, kernel_size=1, stride=1, bias=True)
        self.mlp1_bn = nn.Identity()

        self.mlp2_lif = neuron.LIFNode(tau=2.0, detach_reset=True)
        self.mlp2_conv = nn.Conv2d(hidden_features, out_features, kernel_size=1, stride=1, bias=True)
        self.mlp2_bn = nn.Identity()

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        # x: [B, C, H, W]  (single-step, no T dimension)
        x = self.mlp1_lif(x)
        x = self.mlp1_conv(x)
        x = self.mlp1_bn(x)

        x = self.mlp2_lif(x)
        x = self.mlp2_conv(x)
        x = self.mlp2_bn(x)
        return x


class SpikingSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads

        self.proj_lif = neuron.LIFNode(tau=2.0, detach_reset=True)
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.q_bn = nn.Identity()
        self.q_lif = neuron.LIFNode(tau=2.0, detach_reset=True)

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.k_bn = nn.Identity()
        self.k_lif = neuron.LIFNode(tau=2.0, detach_reset=True)

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.v_bn = nn.Identity()
        self.v_lif = neuron.LIFNode(tau=2.0, detach_reset=True)

        self.attn_lif = neuron.LIFNode(tau=2.0, v_threshold=0.5, detach_reset=True)
        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.Identity()

    def forward(self, x):
        # x: [B, C, H, W]
        x = self.proj_lif(x)

        # Flatten spatial dims -> [B, C, N] where N = H*W
        B, C, H, W = x.shape
        x = x.flatten(2)  # [B, C, H*W]
        N = x.shape[2]

        q_conv_out = self.q_conv(x)
        q_conv_out = self.q_bn(q_conv_out)
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

        k_conv_out = self.k_conv(x)
        k_conv_out = self.k_bn(k_conv_out)
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.transpose(-1, -2).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

        v_conv_out = self.v_conv(x)
        v_conv_out = self.v_bn(v_conv_out)
        v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

        attn = (q @ k.transpose(-2, -1))
        x = (attn @ v) * 0.125

        x = x.transpose(1, 2).reshape(B, N, C).contiguous()
        x = self.attn_lif(x)
        x = x.transpose(-1, -2)  # [B, C, N]
        x = self.proj_bn(self.proj_conv(x)).reshape(B, C, H, W)
        return x


class SpikingTransformer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = SpikingSelfAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                           attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        self.drop_path = nn.Identity()  # DropPath disabled for export
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        # Official structure: NO pre-LayerNorm (x + attn(x), not x + attn(norm1(x)))
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class SpikingTokenizer(nn.Module):
    def __init__(self, img_size_h=32, img_size_w=32, patch_size=4, in_channels=3, embed_dims=384):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]
        patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.patch_size = patch_size
        self.C = in_channels
        self.H, self.W = self.image_size[0] // patch_size[0], self.image_size[1] // patch_size[1]
        self.num_patches = self.H * self.W

        self.block0_conv = nn.Conv2d(in_channels, embed_dims // 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.block0_bn = nn.Identity()

        self.block1_lif = neuron.LIFNode(tau=2.0, detach_reset=True)
        self.block1_conv = nn.Conv2d(embed_dims // 8, embed_dims // 4, kernel_size=3, stride=1, padding=1, bias=False)
        self.block1_bn = nn.Identity()

        self.block2_lif = neuron.LIFNode(tau=2.0, detach_reset=True)
        self.block2_conv = nn.Conv2d(embed_dims // 4, embed_dims // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.block2_bn = nn.Identity()

        self.block3_lif = neuron.LIFNode(tau=2.0, detach_reset=True)
        self.block3_mp = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.block3_conv = nn.Conv2d(embed_dims // 2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.block3_bn = nn.Identity()

        self.block4_lif = neuron.LIFNode(tau=2.0, detach_reset=True)
        self.block4_mp = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.block4_conv = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.block4_bn = nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.block0_conv(x)
        x = self.block0_bn(x)

        x = self.block1_lif(x)
        x = self.block1_conv(x)
        x = self.block1_bn(x)

        x = self.block2_lif(x)
        x = self.block2_conv(x)
        x = self.block2_bn(x)

        x = self.block3_lif(x)
        x = self.block3_mp(x)
        x = self.block3_conv(x)
        x = self.block3_bn(x)

        x = self.block4_lif(x)
        x = self.block4_mp(x)
        x = self.block4_conv(x)
        x = self.block4_bn(x)

        return x  # [B, C, H, W]


class SpikingformerOfficial(nn.Module):
    def __init__(self,
                 img_size_h=32, img_size_w=32, patch_size=4, in_channels=3, num_classes=10,
                 embed_dims=384, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=4, sr_ratios=1, T=4):
        super().__init__()
        self.T = T
        self.num_classes = num_classes
        self.depths = depths
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]

        self.patch_embed = SpikingTokenizer(
            img_size_h=img_size_h, img_size_w=img_size_w,
            patch_size=patch_size, in_channels=in_channels, embed_dims=embed_dims)

        self.block = nn.ModuleList([
            SpikingTransformer(
                dim=embed_dims, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
                norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(depths)])

        self.head = nn.Linear(embed_dims, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        x = self.patch_embed(x)
        for blk in self.block:
            x = blk(x)
        return x.flatten(2).mean(2)  # [B, C, H, W] -> [B, C]

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


def spikingformer_official_singlestep(pretrained=False, **kwargs):
    model = SpikingformerOfficial(
        img_size_h=32, img_size_w=32,
        patch_size=4, embed_dims=384, num_heads=12, mlp_ratio=4,
        in_channels=3, num_classes=10, qkv_bias=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=4, sr_ratios=1,
        **kwargs
    )
    return model


if __name__ == "__main__":
    model = spikingformer_official_singlestep()
    print(f"Model created. Params: {sum(p.numel() for p in model.parameters()):,}")
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    print("Single-step forward pass OK!")
