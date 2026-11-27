# -*- coding: utf-8 -*-
"""
Fig. 6 定性可视化对比图生成器
=============================================================================
在同一测试划分上加载两个模型的 best 权重（E2 统一协议）：
    · DeepLabV3 (ResNet-50)  outputs/paper/E2_baseline/deeplabv3_r50/best.pth
    · DP-SAM (Ours)          outputs/paper/E2_baseline/dpsam/best.pth
在 NEU-Seg 测试集上全量推理，按「夹杂类 IoU 差距」自动挑选最具代表性的样例
（差距最大者 + 中等者 + DP-SAM 表现良好者），输出
    outputs/paper/figures_v2/fig5_qualitative.png / .pdf

每一行：Original | Ground truth | DeepLabV3 (R50) | DP-SAM (Ours)
标题行标注该样本的夹杂类 IoU，直观呈现失败模式。
"""

import json
import os
import sys

# Windows + Anaconda：torch 与 matplotlib/Intel MKL 各自带一份 OpenMP 运行时，
# 同进程混用会触发 "OMP: Error #15" 直接 abort，须在建进程前放行。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from configs.default import build_config  # noqa: E402
from dpsam.data.datasets import build_dataset, collate_fn  # noqa: E402
from dpsam.utils.accel import build_loader, select_device  # noqa: E402
from dpsam.utils.checkpoint import load_checkpoint  # noqa: E402
from baseline_models import build_baseline  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "paper")
FIGDIR = os.path.join(OUT, "figures_v2")
CKPT_DL = os.path.join(OUT, "E2_baseline", "deeplabv3_r50", "best.pth")
CKPT_DP = os.path.join(OUT, "E2_baseline", "dpsam", "best.pth")
CACHE = os.path.join(OUT, "_qualitative_cache.npz")

CLASSES = ["Background", "Inclusion", "Patch", "Scratch"]
# 与 GT/预测色板一致（灰度打印靠形状区分）
COLORS = ["#E8E8E8", "#D55E00", "#0072B2", "#009E73"]


def build_cfg():
    prot = {
        "sam.image_size": 256,
        "sam.checkpoint": "weights/sam_vit_b_01ec64.pth",
        "data.dataset": "NEU-Seg",
        "data.root": os.path.join("data", "NEU-Seg"),
        "data.num_classes": 4,
        "data.num_workers": 0,
        "lora.target_modules": ("q", "v"),
        "lora.r_max": 16,
        "lora.r_min": 4,
        "lora.depth_decay": True,
        "lora.dropout": 0.0,
        "train.device": "auto",
        "train.batch_size": 16,
    }
    return build_config(**prot)


@torch.no_grad()
def collect(cfg, device, limit=None):
    """全量推理测试集，缓存图像/标签/两模型预测（仅含夹杂类的样本）。"""
    ds = build_dataset(cfg, "test")
    loader = build_loader(ds, 16, device, shuffle=False,
                          num_workers=0, collate_fn=collate_fn)
    print(f"[Data] test n={len(ds)}")

    dl = build_baseline("deeplabv3_r50", num_classes=4, in_channels=1,
                        pretrained=True)
    load_checkpoint(CKPT_DL, dl, map_location="cpu", strict=False)
    dl.to(device).eval()

    from dpsam.models.dp_sam import build_dp_sam
    dp = build_dp_sam(cfg, num_classes=4)
    load_checkpoint(CKPT_DP, dp, map_location="cpu", strict=False)
    dp.to(device).eval()

    rec = []
    n_seen = 0
    for bi, batch in enumerate(loader):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        ts = masks.shape[-2:]
        p_dl = dl(images, target_size=ts)["pred"]
        p_dp = dp(images, target_size=ts)["pred"]
        for b in range(images.shape[0]):
            gt = masks[b].cpu().numpy()
            if (gt == 1).sum() == 0:          # 只保留含夹杂类的样本
                n_seen += 1
                continue
            a = p_dl[b].cpu().numpy()
            c = p_dp[b].cpu().numpy()
            iou_dl = _iou(a, gt, 1)
            iou_dp = _iou(c, gt, 1)
            rec.append({
                "name": batch["name"][b],
                "img": (images[b, 0].float().cpu().numpy() * 255).astype("uint8"),
                "gt": gt.astype("uint8"),
                "dl": a.astype("uint8"),
                "dp": c.astype("uint8"),
                "iou_dl": iou_dl,
                "iou_dp": iou_dp,
                "gap": iou_dl - iou_dp,
            })
            n_seen += 1
        if (bi + 1) % 10 == 0:
            print(f"  batch {bi+1} | 含夹杂样本累计 {len(rec)}")
    print(f"[Data] 含夹杂类样本 {len(rec)} / 测试集 {n_seen}")
    return rec


def _iou(pred, gt, cls):
    inter = np.logical_and(pred == cls, gt == cls).sum()
    union = np.logical_or(pred == cls, gt == cls).sum()
    return float(inter) / float(union) if union > 0 else float("nan")


def pick(rec):
    """挑选 3 个样例：差距最大、差距中位、DP-SAM 最优。"""
    rec_sorted = sorted(rec, key=lambda r: -r["gap"])
    n = len(rec_sorted)
    chosen = [rec_sorted[0], rec_sorted[n // 2]]
    best = max(rec, key=lambda r: r["iou_dp"])
    if best["name"] not in {c["name"] for c in chosen}:
        chosen.append(best)
    else:
        chosen.append(rec_sorted[min(2, n - 1)])
    return chosen


def render(chosen, path_prefix):
    cmap = ListedColormap(COLORS)
    n = len(chosen)
    fig, axes = plt.subplots(n, 4, figsize=(6.9, 1.72 * n + 0.55))
    titles = ["Original", "Ground truth", "DeepLabV3 (R50)", "DP-SAM (Ours)"]
    for i, r in enumerate(chosen):
        panels = [(r["img"], "gray", 0, 255, None),
                  (r["gt"], cmap, 0, 3, None),
                  (r["dl"], cmap, 0, 3, r["iou_dl"]),
                  (r["dp"], cmap, 0, 3, r["iou_dp"])]
        for j, (arr, cm, v0, v1, iou) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(arr, cmap=cm, vmin=v0, vmax=v1,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.6)
            if i == 0:
                ax.set_title(titles[j], fontsize=8.5, pad=3)
            if iou is not None:
                ax.set_xlabel(f"Inclusion IoU: {iou*100:.1f}%", fontsize=7.5,
                              labelpad=1.5)
        # 行首标注
        axes[i, 0].set_ylabel(f"#{i+1}", fontsize=8, rotation=0, labelpad=8,
                              va="center")
    leg = [Patch(facecolor=COLORS[k], edgecolor="black", linewidth=0.4,
                 label=CLASSES[k]) for k in range(4)]
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{path_prefix}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[Fig] {path_prefix}.png/.pdf")


def main():
    cfg = build_cfg()
    device = select_device("auto")
    print(f"[Device] {device}")
    if os.path.isfile(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        rec = list(z["rec"])
        print(f"[Cache] 复用 {len(rec)} 条样本")
    else:
        rec = collect(cfg, device)
        os.makedirs(FIGDIR, exist_ok=True)
        np.savez_compressed(CACHE, rec=np.array(rec, dtype=object))
    chosen = pick(rec)
    for r in chosen:
        print(f"  pick {r['name']:<22s} IoU_DL={r['iou_dl']*100:5.1f}  "
              f"IoU_DP={r['iou_dp']*100:5.1f}  gap={r['gap']*100:5.1f}")
    render(chosen, "fig5_qualitative")
    with open(os.path.join(FIGDIR, "fig5_selection.json"), "w",
              encoding="utf-8") as f:
        json.dump([{k: (v if not isinstance(v, np.ndarray) else None)
                    for k, v in r.items()} for r in chosen],
                  f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
