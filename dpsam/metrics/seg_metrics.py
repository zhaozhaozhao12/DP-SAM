# -*- coding: utf-8 -*-
"""
分割评价指标（论文 3.3 / 式 15~19）
=============================================================================
式 (15) IoU_c  = TP_c / (TP_c + FP_c + FN_c)
式 (16) mIoU   = (1/C) Σ IoU_c
式 (17) Dice_c = 2TP_c / (2TP_c + FP_c + FN_c)
式 (18) mPA    = (1/C) Σ TP_c / (TP_c + FN_c)
式 (19) HD95   = max{ P95( min_{b∈∂B} ||a-b||, a∈∂A ), P95( min_{a∈∂A} ||b-a||, b∈∂B ) }

另有 BIoU（边界交并比）：仅在真值与预测的边界带内计算 IoU，
对轮廓精度更敏感 —— 论文表 2 用它衡量细长缺陷的边界质量。
"""

from typing import Dict, List

import torch

from ..utils.geometry import boundary_of, distance_to


class ConfusionMatrix:
    """逐样本累积的混淆矩阵，支持忽略索引。"""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.mat = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        """pred / gt: [H, W] 整数张量"""
        valid = (gt != self.ignore_index) & (gt >= 0) & (gt < self.num_classes)
        p = pred[valid].long().flatten()
        g = gt[valid].long().flatten()
        idx = self.num_classes * g + p
        self.mat += torch.bincount(idx, minlength=self.num_classes ** 2
                                   ).reshape(self.num_classes, self.num_classes
                                             ).to(torch.float64)

    def iou(self) -> torch.Tensor:
        tp = self.mat.diag()
        fp = self.mat.sum(0) - tp
        fn = self.mat.sum(1) - tp
        return tp / (tp + fp + fn).clamp(min=1e-12)

    def dice(self) -> torch.Tensor:
        tp = self.mat.diag()
        fp = self.mat.sum(0) - tp
        fn = self.mat.sum(1) - tp
        return 2 * tp / (2 * tp + fp + fn).clamp(min=1e-12)

    def pixel_acc(self) -> torch.Tensor:
        tp = self.mat.diag()
        fn = self.mat.sum(1) - tp
        return tp / (tp + fn).clamp(min=1e-12)


class SegMetrics:
    """论文 3.3 的全部定量指标（mIoU / mPA / Dice / BIoU / HD95）。"""

    def __init__(self, num_classes: int = 4, include_background: bool = True,
                 boundary_width: int = 2, hd_percentile: float = 95.0,
                 ignore_index: int = 255):
        self.num_classes = num_classes
        self.include_background = include_background
        self.boundary_width = boundary_width
        self.hd_percentile = hd_percentile
        self.ignore_index = ignore_index
        self.cm = ConfusionMatrix(num_classes, ignore_index)
        self.biou_sum, self.biou_cnt = 0.0, 0
        self.hd95_sum, self.hd95_cnt = 0.0, 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor, detail: bool = True):
        """
        累积一个样本。

        Args:
            pred:   [H, W] 预测类别索引
            gt:     [H, W] 真值类别索引
            detail: 是否计算 BIoU / HD95。
                    这两项需要逐样本距离变换（式 19），是评估的主要耗时来源；
                    验证集很大时可由调用方抽样关闭，mIoU/mPA/Dice 仍按全量统计。
        """
        self.cm.update(pred, gt)
        if not detail:
            return
        # 边界指标按“前景 vs 背景”的二值形式计算（论文 3.3 的 BIoU 定义）
        p_bin, g_bin = (pred > 0), ((gt > 0) & (gt != self.ignore_index))
        biou = boundary_iou(p_bin, g_bin, self.boundary_width)
        if biou is not None:
            self.biou_sum += biou
            self.biou_cnt += 1
        hd = hd95(p_bin, g_bin, self.hd_percentile)
        if hd is not None:
            self.hd95_sum += hd
            self.hd95_cnt += 1

    def summary(self) -> Dict[str, float]:
        iou = self.cm.iou().numpy()
        dice = self.cm.dice().numpy()
        pa = self.cm.pixel_acc().numpy()
        sl = slice(0, self.num_classes) if self.include_background else slice(1, self.num_classes)
        out = {
            "mIoU": float(iou[sl].mean()) * 100.0,
            "mPA": float(pa[sl].mean()) * 100.0,
            "Dice": float(dice[sl].mean()) * 100.0,
            "BIoU": (self.biou_sum / max(self.biou_cnt, 1)) * 100.0,
            "HD95": self.hd95_sum / max(self.hd95_cnt, 1),
        }
        out["per_class_IoU"] = [float(v) * 100.0 for v in iou]
        return out


# ---------------------------------------------------------------------------
# 边界交并比 BIoU
# ---------------------------------------------------------------------------
@torch.no_grad()
def boundary_iou(pred: torch.Tensor, gt: torch.Tensor, width: int = 2):
    """
    BIoU：仅在真值与预测的边界带内计算交并比（对轮廓精度更敏感）。
    pred / gt: bool [H, W]
    """
    if pred.dim() == 3:
        pred, gt = pred[0], gt[0]
    if not gt.any():
        return None
    gb = boundary_of(gt)
    if not gb.any():
        return None
    # 取真值轮廓的邻域作为评价区域，再与预测轮廓求交并
    dist = distance_to(gb.unsqueeze(0))[0]
    band = dist <= width
    pb = boundary_of(pred) & band
    inter = (pb & gb).sum().item()
    union = (pb | gb).sum().item()
    if union == 0:
        return None
    return inter / union


# ---------------------------------------------------------------------------
# 式 (19) HD95
# ---------------------------------------------------------------------------
@torch.no_grad()
def hd95(pred: torch.Tensor, gt: torch.Tensor, percentile: float = 95.0):
    if pred.dim() == 3:
        pred, gt = pred[0], gt[0]
    if not pred.any() or not gt.any():
        return None
    pb, gb = boundary_of(pred), boundary_of(gt)
    if not pb.any() or not gb.any():
        return None
    d1 = distance_to(gb.unsqueeze(0))[0][pb]      # 预测轮廓 → 真值轮廓
    d2 = distance_to(pb.unsqueeze(0))[0][gb]      # 真值轮廓 → 预测轮廓
    h1 = torch.quantile(d1.float(), percentile / 100.0).item()
    h2 = torch.quantile(d2.float(), percentile / 100.0).item()
    return max(h1, h2)


def format_metrics(m: Dict[str, float], class_names: List[str] = None) -> str:
    base = (f"mIoU {m['mIoU']:.2f} | mPA {m['mPA']:.2f} | Dice {m['Dice']:.2f} | "
            f"BIoU {m['BIoU']:.2f} | HD95 {m['HD95']:.2f}")
    if class_names and "per_class_IoU" in m:
        per = "  ".join(f"{n}:{v:.2f}" for n, v in zip(class_names, m["per_class_IoU"]))
        base += f"\n  分类别 IoU(%) -> {per}"
    return base
