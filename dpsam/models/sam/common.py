# -*- coding: utf-8 -*-
"""SAM 通用组件：LayerNorm2d、MLPBlock、窗口划分/还原。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """通道维 LayerNorm（输入 [B,C,H,W]），与 SAM 官方实现一致。"""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class MLPBlock(nn.Sequential):
    """SAM 中的前馈网络：Linear -> GELU -> Linear。"""

    def __init__(self, embedding_dim: int, mlp_dim: int, act=nn.GELU):
        super().__init__(
            nn.Linear(embedding_dim, mlp_dim),
            act(),
            nn.Linear(mlp_dim, embedding_dim),
        )


def window_partition(x: torch.Tensor, window_size: int):
    """
    把特征图切分为不重叠窗口，不足部分在右侧/下方补零。

    Args:
        x: [B, H, W, C]
    Returns:
        windows: [B * num_windows, window_size, window_size, C]
        (Hp, Wp): 补齐后的高宽，用于还原
    """
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h or pad_w:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w

    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows: torch.Tensor, window_size: int, pad_hw, hw):
    """
    window_partition 的逆操作。

    Args:
        windows: [B * num_windows, window_size, window_size, C]
        pad_hw: 补齐后的 (Hp, Wp)
        hw:     原始 (H, W)
    """
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x
