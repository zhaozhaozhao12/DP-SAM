# -*- coding: utf-8 -*-
"""
边界带加权交叉熵损失（论文 2.6 / 式 12）
=============================================================================
    L_Bnd = -(1/|B|) Σ_{n∈B} w_n [ y_n log p_n + (1-y_n) log(1-p_n) ]
    B    = { n | dist(n, ∂M_gt) ≤ d }
    w_n  = 与距离负相关的权重

作用：仅在真值轮廓附近的“边界带”内计算加权交叉熵，强制模型关注轮廓区域，
针对性改善细长划痕/裂纹的边界连续性问题（论文 2.6、结论 (3)）。

    论文 3.2：边界带宽度 d = 3
"""

import torch
import torch.nn as nn

from ..utils.geometry import boundary_band


class BoundaryLoss(nn.Module):
    def __init__(self, width: int = 3, weight_max: float = 4.0):
        """
        Args:
            width:      边界带宽度 d
            weight_max: w_n 的上界。越靠近轮廓权重越大：
                        w_n = 1 + (weight_max - 1) · (1 - dist_n / (d + 1))
        """
        super().__init__()
        self.width = width
        self.weight_max = weight_max

    @torch.no_grad()
    def _weights(self, target: torch.Tensor):
        """返回边界带掩码 band 与权重 w_n。"""
        bnd, dist = boundary_band(target > 0.5, self.width)   # dist: 到轮廓的距离
        band = (dist <= self.width) & (dist >= 0)
        # w_n 与距离负相关：轮廓上取 weight_max，边界带外沿衰减到 1
        w = 1.0 + (self.weight_max - 1.0) * (1.0 - dist / (self.width + 1.0)).clamp(0, 1)
        w = w * band.float()
        return band, w

    def forward(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prob:   [B, 1, H, W] 前景概率
            target: [B, 1, H, W] 或 [B, H, W]，0/1 真值
        """
        if target.dim() == 3:
            target = target.unsqueeze(1)
        p = prob.clamp(1e-6, 1.0 - 1e-6)
        y = target.float()

        band, w = self._weights(y)
        ce = -(y * p.log() + (1.0 - y) * (1.0 - p).log())
        ce = ce * w

        denom = w.sum().clamp(min=1.0)          # |B| 的加权形式
        return ce.sum() / denom
