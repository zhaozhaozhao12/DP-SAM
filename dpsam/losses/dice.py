# -*- coding: utf-8 -*-
"""
Dice 损失（论文 2.6 / 式 11）
=============================================================================
    L_Dice = 1 - ( 2·Σ p_n y_n + ε ) / ( Σ p_n + Σ y_n + ε )

从区域重叠角度优化整体一致性，天然对正负样本量级差异不敏感；
论文同时指出：单纯使用 Dice 对边界像素的错分不够敏感，
会导致掩膜边缘锯齿与断裂，因此需要式 (12) 的边界项补足。
"""

import torch
import torch.nn as nn


def dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1.0,
              reduction: str = "mean", valid: torch.Tensor = None) -> torch.Tensor:
    p = prob.reshape(prob.shape[0], -1)
    y = target.reshape(target.shape[0], -1).float()
    if valid is not None:
        v = valid.reshape(valid.shape[0], -1).float()
        p, y = p * v, y * v
    inter = (p * y).sum(dim=1)
    union = p.sum(dim=1) + y.sum(dim=1)
    loss = 1.0 - (2.0 * inter + eps) / (union + eps)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.eps, self.reduction = eps, reduction

    def forward(self, prob, target, valid=None):
        return dice_loss(prob, target, self.eps, self.reduction, valid)


def bce_dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1.0):
    """式 (6)：L_DPG = L_BCE(S, down(M_gt)) + L_Dice(S, down(M_gt))"""
    bce = torch.nn.functional.binary_cross_entropy(
        prob.clamp(1e-6, 1 - 1e-6), target.float(), reduction="mean")
    return bce, dice_loss(prob, target, eps=eps)
