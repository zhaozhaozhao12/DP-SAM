# -*- coding: utf-8 -*-
"""
论文插图生成 v2（JEI / SPIE 投稿规范，配合论文大纲_重构版）
=============================================================================
输出 outputs/paper/figures_v2/：
    fig1_architecture    DP-SAM 总体架构（冻结主干 + 可插拔适配组件）
    fig2_ablation        组件累积消融柱状图（标注 Δ，突出 DPG 负贡献）
    fig3_main_compare    NEU-Seg 测试集主对比（mIoU 柱状图 + 可训练参数量对照）
    fig4_perclass_iou    分类别 IoU 分组柱状图
    fig6_label_efficiency 标注效率折线图（5%–100%，四模型）
    fig5_qualitative     定性可视化（由 make_qualitative.py 生成）
    （图号按正文首次引用顺序：Fig.5 定性对比在 §5.3，Fig.6 标注效率在 §5.4）

规范要点（SPIE）：
  * 300 dpi 位图 + 矢量 PDF 双输出
  * 灰度打印可读：以填充图案(hatch)+明度区分，不依赖颜色
  * 线宽 0.6–1.2 pt，字号 8–11 pt，坐标轴向内
  * 单栏宽度：整幅图 6.9 in，半幅 3.4 in
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "paper")
FIGDIR = os.path.join(OUT, "figures_v2")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "grid.linewidth": 0.4,
    "axes.axisbelow": True,
})

FULL_W, HALF_W = 6.9, 3.4

# 灰度安全的填充样式（配合 hatch 保证黑白可辨）
def style(i):
    grays = ["#F2F2F2", "#C6C6C6", "#969696", "#666666", "#3C3C3C", "#1A1A1A"]
    return grays[i % len(grays)]


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"[Fig] {name}.png/.pdf")


# ----------------------------------------------------------------------------
# Fig. 1  DP-SAM architecture
# ----------------------------------------------------------------------------
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(FULL_W, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    FROZEN = dict(facecolor="#E8E8E8", edgecolor="black", linewidth=0.9,
                  boxstyle="round,pad=0.10")
    TRAIN = dict(facecolor="#FFFFFF", edgecolor="black", linewidth=0.9,
                 boxstyle="round,pad=0.10", hatch="\\\\\\\\")
    IO = dict(facecolor="#FFFFFF", edgecolor="black", linewidth=0.9,
              boxstyle="round,pad=0.10")

    def box(x, y, w, h, text, style_dict, fs=8.5, bold=False, hatched=False):
        p = mpatches.FancyBboxPatch((x, y), w, h, **style_dict)
        ax.add_patch(p)
        weight = "bold" if bold else "normal"
        bbox = dict(facecolor="white", edgecolor="none", alpha=0.95,
                    pad=1.2) if hatched else None
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=weight, zorder=5, bbox=bbox)

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black",
                                    linestyle=ls, shrinkA=0.5, shrinkB=0.5))

    # 输入与适配
    box(0.3, 8.6, 1.95, 0.95, "Input image\n1-ch, $256\\times256$", IO, fs=8)
    box(0.3, 6.9, 1.95, 0.95, "InputAdapter\n$1\\!\\rightarrow\\!3$ conv+norm",
        TRAIN, fs=7.5, hatched=True)
    arrow(1.275, 8.6, 1.275, 7.85)

    # 冻结编码器 + LoRA
    box(2.7, 6.6, 3.3, 3.0, "SAM image encoder (ViT-B)\n12 blocks, 768 dim\n\n"
                            "[ F R O Z E N ]", FROZEN, fs=8.5)
    box(6.5, 7.5, 3.3, 1.3, "LoRA  $r=16$,  $\\Delta W=BA$\n"
                            "on $W_q,\\,W_k,\\,W_v,\\,W_o$", TRAIN, fs=7.5,
        hatched=True)
    arrow(2.25, 7.375, 2.7, 7.375)
    arrow(6.0, 8.1, 6.5, 8.1)

    # 图像嵌入
    box(2.7, 5.0, 3.3, 0.85, "Image embedding  $64\\!\\times\\!64\\!\\times\\!256$",
        IO, fs=8)
    arrow(4.35, 6.6, 4.35, 5.85)

    # DPG 分支
    box(0.3, 4.55, 1.95, 1.05, "DPG\ndynamic prompt\ngenerator", TRAIN, fs=7.5,
        hatched=True)
    arrow(2.7, 5.42, 2.25, 5.2)
    box(0.3, 3.15, 1.95, 0.85, "Dense prompts", IO, fs=8)
    arrow(1.275, 4.55, 1.275, 4.0)

    # MSG 解码器
    box(2.7, 2.85, 3.3, 1.35, "MSG-Decoder\nmulti-scale gated upsampling",
        TRAIN, fs=8.5, hatched=True)
    arrow(4.35, 5.0, 4.35, 4.2)
    arrow(2.25, 3.55, 2.7, 3.55)

    # 输出与损失
    box(2.7, 1.25, 3.3, 0.85, "Mask logits  $4\\!\\times\\!256\\!\\times\\!256$",
        IO, fs=8)
    arrow(4.35, 2.85, 4.35, 2.1)
    box(6.6, 1.25, 3.2, 1.6,
        "Composite loss\n$\\mathcal{L}_{focal}+\\mathcal{L}_{dice}"
        "+\\mathcal{L}_{tversky}$\n$+\\mathcal{L}_{bnd}+\\lambda\\mathcal{L}_{dpg}$",
        IO, fs=7.5)
    arrow(6.0, 1.675, 6.6, 1.675)

    leg = [mpatches.Patch(facecolor="#E8E8E8", edgecolor="black",
                          label="Frozen backbone (86.99 M, 0 trainable)"),
           mpatches.Patch(facecolor="#FFFFFF", edgecolor="black", hatch="\\\\\\\\",
                          label="Trainable modules (5.78 M, 6.25%)")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 0.03),
              ncol=2, frameon=False, fontsize=8)

    fig.tight_layout()
    _save(fig, "fig1_architecture")


# ----------------------------------------------------------------------------
# Fig. 2  Component-wise cumulative ablation
# ----------------------------------------------------------------------------
ABL = [
    ("A  frozen encoder +\n vanilla decoder", 25.49, None),
    ("B  + InputAdapter", 35.91, 10.42),
    ("C  + LoRA", 70.84, 34.93),
    ("D  + DPG", 64.35, -6.50),
    ("E  + MSG-Decoder", 71.46, 7.12),
    ("F  + boundary loss\n (full DP-SAM)", 73.95, 2.48),
]
ABL_SHORT = ["A", "B", "C", "D", "E", "F"]


def fig2_ablation():
    vals = [v for _, v, _ in ABL]
    deltas = [d for _, _, d in ABL]
    fig, ax = plt.subplots(figsize=(FULL_W, 3.3))
    x = np.arange(len(vals))
    colors, hatches = [], []
    for i, d in enumerate(deltas):
        if d is not None and d < 0:
            colors.append("#B0B0B0")       # 负贡献：浅灰 + 反斜线
            hatches.append("\\\\\\")
        else:
            colors.append(style(i))        # 正贡献：明度递增
            hatches.append("")
    bars = ax.bar(x, vals, width=0.62, color=colors, edgecolor="black",
                  linewidth=0.8)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 4.6, f"{v:.2f}",
                ha="center", fontsize=8)
        if deltas[i] is not None:
            sign = "+" if deltas[i] > 0 else ""
            ax.text(b.get_x() + b.get_width() / 2, v + 1.3,
                    f"$\\Delta$ {sign}{deltas[i]:.2f}", ha="center",
                    fontsize=7.5, style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n{ABL[i][0].split('  ', 1)[1]}"
                        for i, s in enumerate(ABL_SHORT)], fontsize=7.5)
    ax.set_ylabel("mIoU (%)")
    ax.set_ylim(0, 85)
    ax.set_xlabel("Cumulative configuration (each row adds one component)")
    # 对照：F 去掉 DPG 的 leave-one-out（表 4 中 G 行）
    ax.axhline(71.91, color="black", ls="--", lw=0.9)
    ax.text(-0.42, 72.6, "G: F without the DPG  (71.91)", fontsize=7.5,
            ha="left", va="bottom", style="italic")
    fig.tight_layout()
    _save(fig, "fig2_ablation_components")


# ----------------------------------------------------------------------------
# Fig. 3  Main comparison on NEU-Seg
# ----------------------------------------------------------------------------
MAIN = [
    ("DeepLabV3\n(R50)", 82.13, 39.63),
    ("LR-ASPP\n(MBV3)", 81.95, 3.22),
    ("SegFormer\n-B0", 80.61, 3.71),
    ("FCN-8s\n(R50)", 80.41, 32.94),
    ("DeepLabV3\n(MBV3)", 79.41, 11.02),
    ("U-Net", 78.72, 17.46),
    ("DP-SAM\n(Ours)", 75.37, 5.78),
]


def fig3_main_compare():
    names = [n for n, _, _ in MAIN]
    vals = [v for _, v, _ in MAIN]
    params = [p for _, _, p in MAIN]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 3.2),
                                  gridspec_kw={"width_ratios": [1.75, 1.0]})

    # ---- (a) mIoU bars ----
    x = np.arange(len(vals))
    colors = ["#8A8A8A"] * len(vals)
    colors[-1] = "#FFFFFF"
    bars = ax.bar(x, vals, width=0.62, color=colors, edgecolor="black",
                  linewidth=0.8)
    bars[-1].set_hatch("///")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}",
                ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel("Test mIoU (%)")
    ax.set_ylim(70, 86)
    ax.set_title("(a) Accuracy under identical training protocol", fontsize=9)
    # 差距标注
    ax.annotate("", xy=(6, 75.37), xytext=(6, 82.13),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="black"))
    ax.text(6.05, 78.6, "$-$6.76", fontsize=7.5, fontweight="bold")

    # ---- (b) accuracy vs trainable parameters ----
    ax2.grid(True, alpha=0.25, linestyle=":", linewidth=0.4)
    for i, (nm, v, p) in enumerate(MAIN):
        ours = nm.startswith("DP-SAM")
        ax2.scatter(p, v, s=95 if ours else 42,
                    marker="*" if ours else "o",
                    facecolor="#FFFFFF" if ours else style(2),
                    edgecolor="black", linewidth=0.7, zorder=3)
        ax2.annotate(nm.replace("\n", " "), (p, v), textcoords="offset points",
                     xytext=(5, -3) if not ours else (5, -9), fontsize=6.8)
    ax2.set_xscale("log")
    ax2.set_xticks([3, 5, 10, 20, 40])
    ax2.set_xticklabels(["3", "5", "10", "20", "40"])
    ax2.set_xlabel("Trainable parameters (M, log scale)")
    ax2.set_ylabel("Test mIoU (%)")
    ax2.set_ylim(72, 86)
    ax2.set_title("(b) Accuracy--parameter trade-off", fontsize=9)

    fig.tight_layout()
    _save(fig, "fig3_main_comparison")


# ----------------------------------------------------------------------------
# Fig. 4  Per-class IoU
# ----------------------------------------------------------------------------
PERCLASS = {
    "DeepLabV3\n(R50)": [96.82, 67.99, 86.55, 77.16],
    "LR-ASPP\n(MBV3)": [96.79, 69.12, 86.60, 75.30],
    "SegFormer\n-B0": [96.47, 64.65, 84.70, 76.63],
    "FCN-8s\n(R50)": [96.44, 63.70, 84.85, 76.65],
    "DeepLabV3\n(MBV3)": [96.34, 65.38, 86.38, 69.53],
    "U-Net": [96.04, 60.81, 82.93, 75.11],
    "DP-SAM\n(Ours)": [95.71, 53.00, 78.64, 74.11],
}
CLASSES = ["Background", "Inclusion", "Patch", "Scratch"]


def fig4_perclass():
    names = list(PERCLASS.keys())
    n_cls = 4
    x = np.arange(n_cls)
    w = 0.82 / len(names)
    fig, ax = plt.subplots(figsize=(FULL_W, 3.4))
    for i, nm in enumerate(names):
        off = x + i * w - 0.41 + w / 2
        ax.bar(off, PERCLASS[nm], width=w, facecolor=style(i),
               edgecolor="black", linewidth=0.5,
               hatch="///" if nm.startswith("DP-SAM") else "", label=nm)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, fontsize=8.5)
    ax.set_ylabel("IoU (%)")
    ax.set_ylim(45, 100)
    ax.set_xlim(-0.55, 3.62)
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.10))
    ax.annotate("", xy=(1.50, 69.12), xytext=(1.50, 53.00),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="black"))
    ax.text(1.55, 61.0, "$-$16.1", fontsize=7.5, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig4_perclass_iou")


# ----------------------------------------------------------------------------
# Fig. 5  Label efficiency
# ----------------------------------------------------------------------------
def fig6_label_efficiency():
    sp = os.path.join(OUT, "E7_label_efficient", "summary.json")
    with open(sp, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    ratios = [0.05, 0.1, 0.25, 0.5, 1.0]
    labels_map = {
        "deeplabv3_r50": ("DeepLabV3 (R50)", "-o"),
        "lraspp_mbv3": ("LR-ASPP (MBV3)", "-s"),
        "segformer_b0": ("SegFormer-B0", "-^"),
        "unet": ("U-Net", "-D"),
        "dpsam": ("DP-SAM (Ours)", "--X"),
    }
    fig, ax = plt.subplots(figsize=(HALF_W * 1.45, 3.2))
    order = ["deeplabv3_r50", "segformer_b0", "unet", "dpsam"]
    for i, k in enumerate(order):
        if k not in rows:
            continue
        ys = [rows[k].get(str(r), rows[k].get(f"{r}", np.nan)) for r in ratios]
        lab, st = labels_map[k]
        lw = 1.4 if k == "dpsam" else 1.0
        ax.plot([r * 100 for r in ratios], ys, st, color=style(5 - i) if k != "dpsam"
                else "#000000", lw=lw, ms=4, label=lab,
                markerfacecolor="white" if k == "dpsam" else None, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 25, 50, 100])
    ax.set_xticklabels(["5", "10", "25", "50", "100"])
    ax.set_xlabel("Ratio of labeled training data (%)")
    ax.set_ylabel("Test mIoU (%)")
    ax.set_ylim(45, 88)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig6_label_efficiency")


def main():
    fig1_architecture()
    fig2_ablation()
    fig3_main_compare()
    fig4_perclass()
    fig6_label_efficiency()
    print("ALL DONE ->", FIGDIR)


if __name__ == "__main__":
    main()
