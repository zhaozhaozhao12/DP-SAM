# -*- coding: utf-8 -*-
"""
Focal 损失（论文 2.6 / 式 10）
=============================================================================
    L_Focal = -(1/N) Σ_n [ a_t · (1 - p_t)^β · log p_t ]

论文动机：细长缺陷的像素占比极低，直接使用交叉熵会因类别极度不平衡而使模型
偏向背景。Focal 项通过 (1-p_t)^β 自动降低易分样本（大量背景像素）的权重，
使优化聚焦在难分的缺陷与边界像素上。

    论文 3.2：a_t = 0.25，β = 2.0
"""

import torch
import torch.nn as nn


def focal_loss(prob: torch.Tensor, target: torch.Tensor, alpha: float = 0.25,
               beta: float = 2.0, eps: float = 1e-6, reduction: str = "mean",
               valid: torch.Tensor = None) -> torch.Tensor:
    """
    Args:
        prob:   [B, 1, H, W] 或 [B, H, W]，前景概率 ∈ [0,1]
        target: 同形，0/1 真值
        alpha:  a_t 中正样本的权重系数
        beta:   聚焦参数 β
        valid:  可选的有效像素掩码
    """
    p = prob.clamp(eps, 1.0 - eps)
    # p_t：正样本取 p，负样本取 1-p；a_t 同理
    p_t = torch.where(target > 0.5, p, 1.0 - p)
    a_t = torch.where(target > 0.5,
                      torch.full_like(p_t, alpha),
                      torch.full_like(p_t, 1.0 - alpha))
    loss = -a_t * (1.0 - p_t).pow(beta) * p_t.log()

    if valid is not None:
        loss = loss * valid.float()
    if reduction == "mean":
        denom = loss.numel() if valid is None else valid.float().sum().clamp(min=1.0)
        return loss.sum() / denom
    if reduction == "sum":
        return loss.sum()
    return loss


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, beta: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha, self.beta, self.reduction = alpha, beta, reduction

    def forward(self, prob, target, valid=None):
        return focal_loss(prob, target, self.alpha, self.beta,
                          reduction=self.reduction, valid=valid)
