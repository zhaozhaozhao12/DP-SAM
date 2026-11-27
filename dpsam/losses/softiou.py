# -*- coding: utf-8 -*-
"""
Soft IoU 损失（可微的 Jaccard 松弛）
=============================================================================
    L_SoftIoU = 1 - ( Σ p_n y_n + ε ) / ( Σ p_n + Σ y_n - Σ p_n y_n + ε )

与 Dice 的关系与区别
-----------------------------------------------------------------------------
    Dice  = 2·|P∩Y| / (|P| + |Y|)
    IoU   =   |P∩Y| / (|P| + |Y| - |P∩Y|)
    两者满足 Dice = 2·IoU / (1 + IoU)，单调等价，但**梯度尺度不同**。

关键差别在分母：Dice 的分母是 |P|+|Y|，IoU 的分母是并集（减掉交集）。
因此当预测与真值已有大量重叠时：
    · Dice 的梯度 ∝ 1/(|P|+|Y|)，随重叠增大而趋缓（容易停在"差不多"）
    · IoU  的梯度 ∝ |Y|/union²，对**残余的假阳性**更敏感

这对我们的场景有直接意义：NEU-Seg 缺陷占比中位 9.06%，
Dice 在"背景大面积正确"时会被稀释，而 IoU 直接盯着缺陷区域的并集，
理论上更利于压掉边界溢出与假阳性团块。

与 Focal 的分工
-----------------------------------------------------------------------------
    Focal 作用于**逐像素难度**（难样本重加权）
    Dice/IoU 作用于**区域级重叠**（整体形状）
    Boundary 作用于**边界带**
三者互补，因此 SoftIoU 以独立加权项加入，不替换任何现有项。

数值注意
-----------------------------------------------------------------------------
    与 dice_loss 一致：valid 掩码先乘到 p 与 y 上，
    使被忽略像素（gt=255）对分子分母的贡献均为 0。
"""

import torch


def soft_iou_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6,
                  reduction: str = "mean", valid: torch.Tensor = None) -> torch.Tensor:
    """
    Args:
        prob:   [B, 1, H, W] 预测概率（已 softmax / sigmoid）
        target: [B, 1, H, W] 软标签（0/1 或 label-smoothing 后的值）
        eps:    平滑项。注意这里的语义与 dice 的 eps 不同——
                dice 的 eps=0.1 是"拉普拉斯平滑量级"（会显著改变损失值），
                这里只作除零保护，默认 1e-6。
        valid:  [B, 1, H, W] bool，False 处不计入
    Returns:
        标量（reduction="mean"）
    """
    p = prob.reshape(prob.shape[0], -1)
    y = target.reshape(target.shape[0], -1).float()
    if valid is not None:
        v = valid.reshape(valid.shape[0], -1).float()
        p, y = p * v, y * v
    inter = (p * y).sum(dim=1)
    union = p.sum(dim=1) + y.sum(dim=1) - inter
    loss = 1.0 - (inter + eps) / (union + eps)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


class SoftIoULoss(torch.nn.Module):
    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        self.eps, self.reduction = eps, reduction

    def forward(self, prob, target, valid=None):
        return soft_iou_loss(prob, target, self.eps, self.reduction, valid)
