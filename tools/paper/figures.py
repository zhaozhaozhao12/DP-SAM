# -*- coding: utf-8 -*-
"""
论文插图生成（期刊级排版）
=============================================================================
输出 outputs/paper/figures/：
    fig1_convergence.pdf/png    训练集损失与验证 mIoU 收敛曲线（各对比方法）
    fig2_perclass.pdf/png       分类别 IoU 分组柱状图
    fig3_ablation.pdf/png       组件累积消融与 LoRA 配置消融条形图
    fig4_efficiency.pdf/png     精度-参数量 / 精度-推理速度 Pareto 散点图
    fig5_qualitative.pdf/png    定性对比三联图（原图 / 真值 / 各方法预测）

规范：300 dpi、Times/serif 字体、矢量 PDF + 位图双格式、黑白打印可读（线型+标记区分）。
"""

import argparse
import glob
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "paper")
FIGDIR = os.path.join(OUT, "figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "SimSun"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

MODEL_LABELS = {
    "unet": "U-Net",
    "fcn_r50": "FCN-8s (R50)",
    "deeplabv3_r50": "DeepLabV3 (R50)",
    "deeplabv3_mbv3": "DeepLabV3 (MBV3)",
    "lraspp_mbv3": "LR-ASPP (MBV3)",
    "segformer_b0": "SegFormer-B0",
    "dpsam": "DP-SAM (Ours)",
}
CLASSES_EN = ["Background", "Inclusion", "Patch", "Scratch"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"[Fig] {name}")


def load_all(pattern):
    rows = []
    for rp in glob.glob(pattern):
        try:
            with open(rp, encoding="utf-8") as f:
                rows.append(json.load(f))
        except Exception:
            pass
    return rows


def fig_convergence(pattern):
    rows = load_all(pattern)
    rows = [r for r in rows if r.get("history")]
    if not rows:
        print("[Fig] 无 history 数据，跳过收敛曲线")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, r in enumerate(rows):
        h = r["history"]
        ep = [x["epoch"] for x in h]
        label = MODEL_LABELS.get(r.get("model"), r.get("model"))
        if r.get("variant"):
            label += f" ({r['variant']})"
        m = MARKERS[i % len(MARKERS)]
        if "train_loss" in h[0]:
            axes[0].plot(ep, [x["train_loss"] for x in h], marker=m, ms=3,
                         lw=1.2, label=label)
        if "mIoU" in h[0]:
            axes[1].plot(ep, [x["mIoU"] for x in h], marker=m, ms=3,
                         lw=1.2, label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation mIoU (%)")
    axes[0].set_title("(a) Training loss")
    axes[1].set_title("(b) Validation mIoU")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig1_convergence")


def fig_perclass(pattern):
    rows = load_all(pattern)
    rows = [r for r in rows if r.get("test", {}).get("per_class_IoU")]
    rows.sort(key=lambda r: -r["test"]["mIoU"])
    if not rows:
        print("[Fig] 无分类别数据，跳过")
        return
    n_cls = len(rows[0]["test"]["per_class_IoU"])
    names = (CLASSES_EN + [f"Class {i}" for i in range(8)])[:n_cls]
    x = np.arange(n_cls)
    w = 0.8 / max(len(rows), 1)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, r in enumerate(rows):
        vals = r["test"]["per_class_IoU"]
        label = MODEL_LABELS.get(r.get("model"), r.get("model"))
        if r.get("variant"):
            label += f" ({r['variant']})"
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w, label=label,
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("IoU (%)")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout()
    _save(fig, "fig2_perclass_iou")


def fig_ablation():
    rows = load_all(os.path.join(OUT, "E4_ablation", "*", "result.json"))
    lora = load_all(os.path.join(OUT, "E5_lora", "*", "result.json"))
    order6 = list("ABCDEF")
    if rows:
        vals, names = [], []
        base = None
        for k in order6:
            r = next((x for x in rows if x.get("variant") == k), None)
            if r is None:
                continue
            v = r.get("test", {}).get("mIoU", r.get("best_val_mIoU", 0))
            if base is None:
                base = v
            vals.append(v)
            names.append(k)
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        bars = ax.bar(range(len(vals)), vals, color="#4477AA",
                      edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}",
                    ha="center", fontsize=8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_ylabel("mIoU (%)")
        ax.set_xlabel("Ablation configuration (cumulative)")
        fig.tight_layout()
        _save(fig, "fig3a_ablation_components")
    if lora:
        vals, names = [], []
        for k in ["L3", "L4", "L5"]:
            r = next((x for x in lora if x.get("variant") == k), None)
            if r is None:
                continue
            vals.append(r.get("test", {}).get("mIoU", r.get("best_val_mIoU", 0)))
            names.append(k)
        if vals:
            fig, ax = plt.subplots(figsize=(4.5, 3.0))
            bars = ax.bar(names, vals, color="#66CCEE", edgecolor="black",
                          linewidth=0.5)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}",
                        ha="center", fontsize=8)
            ax.set_ylabel("mIoU (%)")
            ax.set_xlabel("LoRA configuration")
            fig.tight_layout()
            _save(fig, "fig3b_ablation_lora")


def fig_efficiency(pattern):
    rows = load_all(pattern)
    rows = [r for r in rows if r.get("trainable_M") and r.get("test")]
    if not rows:
        print("[Fig] 无效率数据，跳过")
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for r in rows:
        label = MODEL_LABELS.get(r.get("model"), r.get("model"))
        if r.get("variant"):
            label += f" ({r['variant']})"
        ours = r.get("model") == "dpsam"
        ax.scatter(r["trainable_M"], r["test"]["mIoU"],
                   s=90 if ours else 45,
                   marker="*" if ours else "o",
                   color="#CC3311" if ours else "#332288",
                   edgecolor="black", linewidth=0.5, label=label, zorder=3)
        ax.annotate(label, (r["trainable_M"], r["test"]["mIoU"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (M, log scale)")
    ax.set_ylabel("Test mIoU (%)")
    fig.tight_layout()
    _save(fig, "fig4_accuracy_vs_params")


def main():
    ap = argparse.ArgumentParser("论文插图生成")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if True:
        fig_convergence(os.path.join(OUT, "E2_baseline", "*", "result.json"))
        fig_perclass(os.path.join(OUT, "E2_baseline", "*", "result.json"))
        fig_ablation()
        fig_efficiency(os.path.join(OUT, "E2_baseline", "*", "result.json"))


if __name__ == "__main__":
    main()
