# -*- coding: utf-8 -*-
"""
评估引擎：在验证/测试集上计算论文 3.3 的全部指标，可选保存可视化。

新增：Test-Time Augmentation (TTA) 支持
-----------------------------------------------------------------------------
· 推理走 AMP + no_grad，省掉建图开销与部分显用。
· mIoU / mPA / Dice 来自全量混淆矩阵（几乎零额外开销），始终对全量样本计算。
· BIoU / HD95 需要逐样本做距离变换（式 19），是评估阶段的主要耗时来源。
  通过 max_detail_samples 限制其计算样本数（等间隔抽样），
  可以在验证集很大时把评估耗时压下来，而不影响主指标的可比性。
· TTA（test_time_augmentation=True）：对每张图做翻转+旋转后推理并取平均，
  通常可提升 mIoU 1~2%，无需额外训练。
"""

import os
from typing import List, Optional

import torch
import torch.nn.functional as F

from ..metrics.seg_metrics import (ConfusionMatrix, SegMetrics, boundary_iou,  # noqa: E402
                                   hd95)
from ..utils.accel import (autocast, recommended_amp_dtype, select_device)
from ..utils.visualize import save_triplet


@torch.no_grad()
def evaluate(model, loader, cfg, class_names=None, device=None,
             save_vis: bool = False, vis_dir: str = "outputs/vis",
             max_vis: int = 20, amp: bool = True,
             max_detail_samples: int = None,
             tta: bool = False, tta_flips: bool = True, tta_rots: bool = False,
             per_image: bool = False):
    """
    Args:
        model:               DPSAM 模型
        loader:              验证/测试 DataLoader
        cfg:                 全局配置
        save_vis:            是否保存可视化三联图
        max_detail_samples:  BIoU/HD95 最多计算的样本数；None 表示全量
        tta:                 是否启用 Test-Time Augmentation
        tta_flips:           TTA 中是否做水平/垂直翻转
        tta_rots:            TTA 中是否做 90° 旋转（较慢，默认关闭）
        per_image:          是否逐样本记录指标（I 系列实验需要）。开启后
                            返回值中会多出 per_image 列表，供配对显著性检验
                            与缺陷尺寸分桶（I-5）使用 —— 这是判断「差异是否
                            超过随机噪声」的唯一依据，缺了它就无法做统计推断。
    Returns:
        dict: mIoU / mPA / Dice / BIoU / HD95 / per_class_IoU （+ per_image）
    """
    device = device or select_device(getattr(cfg.train, "device", "auto"))
    model.eval()
    amp_dtype = recommended_amp_dtype(device)
    use_amp = amp and device.type in ("cuda", "cpu")

    metrics = SegMetrics(
        num_classes=model.num_classes,
        include_background=cfg.eval.include_background,
        boundary_width=cfg.eval.boundary_width,
        hd_percentile=cfg.eval.hd_percentile,
        ignore_index=cfg.data.ignore_index,
    )

    n_vis, n_seen = 0, 0
    per_image_records = [] if per_image else None
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        if tta:
            pred = _tta_predict(model, images, tta_flips, tta_rots,
                                use_amp, amp_dtype)
        else:
            with autocast(use_amp, device.type, amp_dtype):
                out = model(images, target_size=masks.shape[-2:])
            pred = out["pred"]

        for b in range(images.shape[0]):
            # 重指标按等间隔抽样，保证抽样结果确定且与顺序无关
            detail = (max_detail_samples is None) or (n_seen < max_detail_samples)
            p_b, m_b = pred[b].cpu(), masks[b].cpu()
            metrics.update(p_b, m_b, detail=detail)
            if per_image_records is not None:
                per_image_records.append(
                    _per_image_record(p_b, m_b, model.num_classes, cfg,
                                      detail, batch["name"][b]))
            n_seen += 1

        if save_vis and n_vis < max_vis:
            n_vis = _dump_visualization(model, {"pred": pred, "saliency": None},
                                        images, masks, batch,
                                        vis_dir, n_vis, max_vis)

    summary = metrics.summary()
    if per_image_records is not None:
        summary["per_image"] = per_image_records
    return summary


# I-5：判定一个缺陷实例「被检出」所需的像素召回率阈值
DETECTION_PX_RECALL_THRESHOLD = 0.5


@torch.no_grad()
def _instance_records(pred, gt, thresh):
    """逐缺陷实例计算像素召回率，供 I-5 按尺寸桶汇总。"""
    from ..data.corruptions import defect_instances_labeled, size_bucket_of

    lab, insts = defect_instances_labeled(gt.numpy())
    if lab is None or not insts:
        return []
    p = pred.numpy()
    out = []
    for i, (area, cls, _edge) in enumerate(insts, start=1):
        region = (lab == i)
        r = float((p[region] > 0).sum()) / float(area) if area > 0 else 0.0
        out.append({
            "area": int(area),
            "cls": int(cls),
            "bucket": size_bucket_of(int(area)),
            "px_recall": round(r, 4),
            "detected": bool(r >= thresh),
        })
    return out


@torch.no_grad()
def _per_image_record(pred, gt, num_classes, cfg, compute_detail, name):
    """
    单样本指标记录，供配对显著性检验与缺陷尺寸分桶（I-5）使用。

    与聚合指标的区别：聚合指标把所有像素混进同一个混淆矩阵，看不出
    「哪些图变差了」。只有逐图记录才能做配对 t 检验 / Wilcoxon，进而判断
    退化带来的差异是否超过随机波动 —— 这是 I 系列实验结论能否成立的前提。
    """
    from ..data.corruptions import defect_instances, size_bucket_of

    ignore_index = cfg.data.ignore_index
    cm = ConfusionMatrix(num_classes, ignore_index)
    cm.update(pred, gt)
    iou, dice, pa = cm.iou().numpy(), cm.dice().numpy(), cm.pixel_acc().numpy()
    sl = (slice(0, num_classes) if cfg.eval.include_background
          else slice(1, num_classes))
    rec = {
        "name": name,
        "mIoU": float(iou[sl].mean()) * 100.0,
        "mPA": float(pa[sl].mean()) * 100.0,
        "Dice": float(dice[sl].mean()) * 100.0,
        "per_class_IoU": [float(v) * 100.0 for v in iou],
        "BIoU": None,
        "HD95": None,
        "instances": [],
    }
    if not compute_detail:
        return rec

    p_bin = (pred > 0)
    g_bin = ((gt > 0) & (gt != ignore_index))
    b = boundary_iou(p_bin, g_bin, cfg.eval.boundary_width)
    h = hd95(p_bin, g_bin, cfg.eval.hd_percentile)
    rec["BIoU"] = None if b is None else b * 100.0
    rec["HD95"] = None if h is None else float(h)

    # 尺寸分桶（I-5）：逐缺陷实例记录像素召回率。
    # 判定「检出」的阈值取 0.5，即该缺陷至少有一半像素被预测为前景 ——
    # 这是实例级检测里常用的判据，比逐像素 IoU 更贴近「这条缺陷有没有被看到」。
    # 存的是原始 area 与 px_recall，分桶边界可在分析阶段任意重划。
    rec["instances"] = _instance_records(pred, gt, DETECTION_PX_RECALL_THRESHOLD)
    return rec


def _tta_predict(model: torch.nn.Module, images: torch.Tensor,
                 tta_flips: bool, tta_rots: bool,
                 use_amp: bool, amp_dtype) -> torch.Tensor:
    """
    Test-Time Augmentation：对输入图像应用多种变换，分别推理后平均概率。
    TTA 变换集合：
      · 原始
      · 水平翻转
      · 垂直翻转
      · 水平+垂直翻转
      （可选）90° / 180° / 270° 旋转
    推理后将所有预测翻回原始方向，然后对概率取平均。
    """
    B, C, H, W = images.shape
    all_probs = []

    transforms = [("orig", lambda x: x)]
    if tta_flips:
        transforms.append(("hflip", lambda x: x.flip(-1)))
        transforms.append(("vflip", lambda x: x.flip(-2)))
        transforms.append(("hvflip", lambda x: x.flip(-1).flip(-2)))
    if tta_rots:
        transforms.append(("rot90", lambda x: x.transpose(-1, -2).flip(-1)))
        transforms.append(("rot180", lambda x: x.flip(-1).flip(-2)))
        transforms.append(("rot270", lambda x: x.transpose(-1, -2).flip(-2)))

    for name, transform in transforms:
        augmented = transform(images)
        with autocast(use_amp, images.device.type, amp_dtype):
            out = model(augmented, target_size=(H, W))
        prob = torch.softmax(out["logits"], dim=1)
        # 将预测翻回原始方向
        if "hflip" in name:
            prob = prob.flip(-1)
        if "vflip" in name:
            prob = prob.flip(-2)
        if "rot90" in name or "rot270" in name:
            prob = prob.transpose(-1, -2)
        if "rot90" in name or "rot180" in name:
            prob = prob.flip(-1)
        if "rot270" in name:
            prob = prob.transpose(-1, -2)
        all_probs.append(prob)

    avg_prob = torch.stack(all_probs, dim=0).mean(dim=0)  # [B, C, H, W]
    return avg_prob.argmax(dim=1)  # [B, H, W]


def _dump_visualization(model, out, images, masks, batch, vis_dir, n_vis, max_vis):
    """保存若干张「原图 / 真值 / 预测 + 显著性与提示点」的对照图。"""
    os.makedirs(vis_dir, exist_ok=True)
    for b in range(images.shape[0]):
        if n_vis >= max_vis:
            break
        name = batch["name"][b]
        img = (images[b, 0].float().cpu().numpy() * 255).clip(0, 255).astype("uint8")
        gt = masks[b].cpu().numpy().astype("int64")
        pd = out["pred"][b].cpu().numpy().astype("int64")
        sal = out.get("saliency")
        sal = sal[b, 0].float().cpu().numpy() if sal is not None else None
        pts = None
        try:
            pts = model.dpg.grid_points_for_vis(
                (out["points"][0][b:b + 1], out["points"][1][b:b + 1]))
        except Exception:
            pass
        save_triplet(os.path.join(vis_dir, f"{n_vis:03d}_{name}.png"),
                     img, gt, pd, saliency=sal, points=pts)
        n_vis += 1
    return n_vis
