# -*- coding: utf-8 -*-
"""
边界感知复合损失（论文 2.6 / 式 13）
=============================================================================
    L = λ1·L_Focal + λ2·L_Dice + λ3·L_Bnd + λ4·L_DPG

    论文 3.2：λ1 = 1.0，λ2 = 1.0，λ3 = 0.5，λ4 = 0.5
    （各权重系数通过验证集网格搜索确定）

    目标 85% mIoU 升级（configs/default.py 已调整默认值）：
      · λ3 提高到 2.0、boundary_width=5、boundary_weight_max=8.0
      · dice_eps 降到 0.1
      · 新增 label_smoothing（防止过度自信）
      · 新增 dynamic_focal_alpha（按类频率倒数加权）
      · 新增 tversky loss（对假阳性更敏感）

多类扩展说明：
    论文式 (10)~(12) 按"缺陷前景 vs 背景"的二值形式给出。
    NEU-Seg 等数据集含多类缺陷，本实现提供两种模式：
      · "binary"       —— 严格按论文，p = 1 - p_背景，y = (gt > 0)
      · "one_vs_rest"  —— 对每个缺陷类 c 逐类计算后取平均
    当类别数 C = 2 时二者完全等价。
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .boundary import BoundaryLoss
from .dice import bce_dice_loss, dice_loss
from .focal import focal_loss
from .softiou import soft_iou_loss


class DPSAMLoss(nn.Module):
    def __init__(self, cfg, num_classes: int = 4):
        """
        Args:
            cfg: configs.default.LossCfg
            num_classes: 类别数（含背景），用于动态 α 计算
        """
        super().__init__()
        self.l1 = cfg.lam_focal
        self.l2 = cfg.lam_dice
        self.l3 = cfg.lam_boundary
        self.l4 = cfg.lam_dpg
        self.alpha, self.beta = cfg.focal_alpha, cfg.focal_beta
        self.eps = cfg.dice_eps
        self.use_boundary = cfg.use_boundary
        self.mode = cfg.multiclass_mode
        self.num_classes = num_classes
        self.boundary = BoundaryLoss(cfg.boundary_width, cfg.boundary_weight_max)
        # 新增
        self.label_smoothing = getattr(cfg, "label_smoothing", 0.0)
        self.dynamic_focal_alpha = getattr(cfg, "dynamic_focal_alpha", False)
        self.use_tversky = getattr(cfg, "use_tversky", False)
        self.tversky_alpha = getattr(cfg, "tversky_alpha", 0.3)
        self.tversky_beta = getattr(cfg, "tversky_beta", 0.7)
        self.lam_tversky = getattr(cfg, "lam_tversky", 0.3)
        # SoftIoU（X1）：独立加权项，λ=0 时完全跳过计算
        self.use_softiou = getattr(cfg, "lam_softiou", 0.0) > 0
        self.lam_softiou = getattr(cfg, "lam_softiou", 0.0)
        self.softiou_eps = getattr(cfg, "softiou_eps", 1e-6)
        # 动态 α 的类频率缓存（由 fit() 调用前设置）
        self.class_freq: Optional[torch.Tensor] = None

    def set_class_freq(self, class_freq: torch.Tensor):
        """在训练开始前由 Trainer 传入各类别像素占比（shape=[C]）。"""
        self.class_freq = class_freq

    # ------------------------------------------------------------------
    def _pairs(self, prob: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor):
        """生成 (概率, 真值) 对：单对（binary）或多对（逐类）。"""
        if self.mode == "binary" or self.num_classes <= 2:
            p = 1.0 - prob[:, 0:1]                       # 前景 = 非背景
            y = ((gt > 0) & (gt != 255)).unsqueeze(1).float()
            return [(p, y)]
        pairs = []
        for c in range(1, self.num_classes):             # 跳过背景类
            pairs.append((prob[:, c:c + 1], (gt == c).unsqueeze(1).float()))
        return pairs

    def _apply_label_smoothing(self, prob: torch.Tensor, gt: torch.Tensor,
                                valid: torch.Tensor) -> tuple:
        """将 one-hot 标签施加 label smoothing：y_smooth = (1-ε)·y + ε/C。"""
        if self.label_smoothing <= 0:
            return prob, gt
        C = prob.shape[1]
        eps = self.label_smoothing
        # 构造 smoothed target
        y_smooth = gt.float() * (1 - eps) + eps / C
        return prob, y_smooth

    # ------------------------------------------------------------------
    def forward(self, logits: torch.Tensor, gt: torch.Tensor,
                saliency: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        AMP 兼容性处理：
            混合精度下主干输出为 fp16，而本损失含 log / exp / 除法等运算，
            fp16 的动态范围不足会导致下溢（典型表现是 BCE 报错或 loss 变 NaN）。
            因此统一关闭 autocast、把输入升到 fp32 后再计算，
            这既规避了精度问题，也保证 CPU/GPU 两种环境下的数值一致。
        """
        dev_type = logits.device.type
        with torch.autocast(device_type=dev_type, enabled=False):
            return self._forward_fp32(
                logits.float(), gt,
                saliency.float() if saliency is not None else None)

    def _forward_fp32(self, logits: torch.Tensor, gt: torch.Tensor,
                      saliency: Optional[torch.Tensor] = None
                      ) -> Dict[str, torch.Tensor]:
        """
        Args:
            logits:   [B, C, H, W] MSG-Decoder 输出的逐类 logits
            gt:       [B, H, W]   类别索引真值（255 为忽略）
            saliency: [B, 1, He, We] DPG 预测的显著性图（式 4）
        Returns:
            dict，含各项损失与 'total'
        """
        B, C, H, W = logits.shape
        valid = (gt != 255)
        gt_v = gt.clone()
        gt_v[~valid] = 0

        # ---- Label Smoothing：在原始整数标签上施加平滑，再构造 pairs ----
        if self.label_smoothing > 0:
            # smoothed_target: [B, C, H, W]，每类单独平滑
            smoothed_target = self._smooth_gt(gt_v, valid, C)
            # 但 pairs 函数仍需要整数标签来构造 one-vs-rest 的 y
            pairs = self._pairs_with_smoothed(logits, smoothed_target, valid)
        else:
            pairs = self._pairs(logits, gt_v, valid)
        n = max(len(pairs), 1)

        l_focal = logits.new_zeros(())
        l_dice = logits.new_zeros(())
        l_tversky = logits.new_zeros(())
        l_bnd = logits.new_zeros(())
        l_softiou = logits.new_zeros(())

        for i, (p, y) in enumerate(pairs):
            # ---- Focal Loss（可选动态 α）----
            alpha = self.alpha
            if self.dynamic_focal_alpha and self.class_freq is not None:
                c_idx = i + 1  # 对应第 i+1 个缺陷类（跳过背景）
                freq = self.class_freq[c_idx].clamp(min=1e-6)
                alpha = 1.0 / (freq * C).clamp(min=0.1)
                alpha = min(alpha, 1.0)
            l_focal = l_focal + focal_loss(p, y, alpha, self.beta,
                                            valid=valid.unsqueeze(1))
            # ---- Dice Loss ----
            l_dice = l_dice + dice_loss(p, y, eps=self.eps, valid=valid.unsqueeze(1))
            # ---- Tversky Loss（可选）----
            if self.use_tversky:
                l_tversky = l_tversky + tversky_loss(p, y,
                                                      self.tversky_alpha, self.tversky_beta,
                                                      valid=valid.unsqueeze(1))
            # ---- Soft IoU Loss（可选，X1）----
            if self.use_softiou:
                l_softiou = l_softiou + soft_iou_loss(p, y, eps=self.softiou_eps,
                                                      valid=valid.unsqueeze(1))
            # ---- Boundary Loss ----
            if self.use_boundary:
                l_bnd = l_bnd + self.boundary(p, y)

        l_focal, l_dice = l_focal / n, l_dice / n
        l_tversky = l_tversky / n if self.use_tversky else logits.new_zeros(())
        l_bnd = l_bnd / n if self.use_boundary else logits.new_zeros(())
        l_softiou = l_softiou / n if self.use_softiou else logits.new_zeros(())

        # ---- 式 (6) DPG 监督 ----
        if saliency is not None and self.l4 > 0:
            tgt = ((gt_v > 0) & (gt_v != 255)).unsqueeze(1).float()
            tgt_down = F.interpolate(tgt, size=saliency.shape[-2:],
                                     mode="bilinear", align_corners=False)
            bce, dsc = bce_dice_loss(saliency, (tgt_down > 0.5).float(), eps=self.eps)
            l_dpg = bce + dsc
        else:
            l_dpg = logits.new_zeros(())

        total = (self.l1 * l_focal + self.l2 * l_dice
                 + self.l3 * l_bnd + self.l4 * l_dpg
                 + (self.lam_tversky * l_tversky if self.use_tversky else 0.0)
                 + (self.lam_softiou * l_softiou if self.use_softiou else 0.0))
        return {
            "total": total,
            "focal": l_focal.detach(),
            "dice": l_dice.detach(),
            "boundary": l_bnd.detach(),
            "dpg": l_dpg.detach(),
            "tversky": l_tversky.detach() if self.use_tversky else l_focal.detach() * 0,
            "softiou": l_softiou.detach(),
        }

    def _pairs_with_smoothed(self, logits: torch.Tensor, smoothed_target: torch.Tensor,
                              valid: torch.Tensor) -> list:
        """
        对 smoothed target 构造 pairs，每个 pair 包含：
          - p: 模型对该类的概率 [B, 1, H, W]
          - y: 该类对应的平滑标签 [B, 1, H, W]（来自 smoothed_target）
        """
        pairs = []
        for c in range(1, self.num_classes):
            p = torch.softmax(logits, dim=1)[:, c:c + 1]  # [B, 1, H, W]
            y = smoothed_target[:, c:c + 1]                # [B, 1, H, W]
            pairs.append((p, y))
        return pairs

    def _smooth_gt(self, gt: torch.Tensor, valid: torch.Tensor, C: int) -> torch.Tensor:
        """将整数标签转为 smoothed one-hot。"""
        eps = self.label_smoothing
        B, H, W = gt.shape
        one_hot = F.one_hot(gt, num_classes=C).float()  # [B, H, W, C]
        # Smooth: (1-eps)*y + eps/C
        smoothed = one_hot * (1 - eps) + eps / C
        # 转回 [B, C, H, W] 并与 valid mask 相乘
        smoothed = smoothed.permute(0, 3, 1, 2)  # [B, C, H, W]
        valid_exp = valid.unsqueeze(1).float()    # [B, 1, H, W]
        return smoothed * valid_exp + (1 - valid_exp) * (eps / C)


def tversky_loss(prob: torch.Tensor, target: torch.Tensor,
                 alpha: float = 0.3, beta: float = 0.7,
                 eps: float = 1e-6, valid: torch.Tensor = None) -> torch.Tensor:
    """
    Tversky 损失（对假阳性更敏感，适合缺陷分割）：
        L_Tversky = 1 - Σ(p·y) / (Σ(p·y) + α·Σ(p·(1-y)) + β·Σ((1-p)·y))
    其中 α 控制假阳性惩罚，β 控制假阴性惩罚。
    当 α=β=0.5 时退化为 Dice Loss；α<β 时对假阴性更敏感（适合少数类）。
    """
    p = prob.reshape(prob.shape[0], -1)
    y = target.reshape(target.shape[0], -1).float()
    if valid is not None:
        v = valid.reshape(valid.shape[0], -1).float()
        p, y = p * v, y * v
    tp = (p * y).sum(dim=1)
    fp = (p * (1 - y)).sum(dim=1)
    fn = ((1 - p) * y).sum(dim=1)
    denom = tp + alpha * fp + beta * fn + eps
    loss = 1.0 - tp / denom
    return loss.mean()

