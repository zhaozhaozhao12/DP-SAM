"""生成 MVA 稿件 Figure 1–7 的矢量图（SVG + PDF）与 PNG 预览。

输出目录：<workspace>/figures_vector/
    Fig1_decomposition_design.svg / .pdf / .png ...

字体以 path 方式嵌入 SVG，不依赖目标机器是否安装该字体。
所有数值来自 DP-SAM/outputs/paper/**/result.json，脚本内不改动任何权重。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

rcParams["svg.fonttype"] = "path"
rcParams["pdf.fonttype"] = 42
rcParams["font.family"] = "DejaVu Sans"
rcParams["font.size"] = 9
rcParams["axes.linewidth"] = 0.7
rcParams["xtick.major.width"] = 0.7
rcParams["ytick.major.width"] = 0.7

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "outputs", "paper")
OUT = os.path.abspath(os.path.join(ROOT, "..", "figures_vector"))
os.makedirs(OUT, exist_ok=True)

INK = "#1b1b1b"
MUTED = "#5b6470"
SAM_A = "#3f6fb5"
SAM_B = "#9db9dd"
CNN_A = "#c1702c"
CNN_B = "#e7bd93"
GREY = "#c9ced6"


def load(rel):
    with open(os.path.join(RES, rel)) as f:
        return json.load(f)


def hist(rel):
    return load(rel)["history"]


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p + ".svg", format="svg", bbox_inches="tight")
    fig.savefig(p + ".pdf", format="pdf", bbox_inches="tight")
    fig.savefig(p + ".png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  ->", os.path.basename(p) + ".svg/.pdf/.png")


def finish(ax, labels_off=()):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in labels_off:
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- Fig 1
def fig1():
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.35)
    ax.axis("off")

    def box(x, y, w, h, text, fc, tc=INK, fs=8.0, bold=False, ec=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=0.8, edgecolor=ec, facecolor=fc, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, zorder=3, fontweight="bold" if bold else "normal", linespacing=1.45)

    ax.text(0.25, 7.05, "Three protocol factors act on one otherwise shared run",
            fontsize=9.0, fontweight="bold", color=INK, va="center")

    rows = [("P1   epoch budget", "12 ep", "24 ep", "removes 2.37 of 6.76 mIoU", SAM_A),
            ("P2   encoder adaptation", "frozen + LoRA", "full fine-tune", "removes 3.19 of 6.76 mIoU", SAM_B),
            ("P3   checkpoint policy", "patience 10", "run to 24 ep", "worth 5.22 mIoU on Magnetic-Tile", CNN_A)]
    for i, (lab, left, right, delta, col) in enumerate(rows):
        y = 5.35 - i * 1.65
        ax.text(0.25, y + 0.95, lab, fontsize=8.6, fontweight="bold", color=INK, va="center")
        box(0.25, y + 0.25, 1.95, 0.58, left, "#ffffff", fs=7.8)
        ax.add_patch(FancyArrowPatch((2.30, y + 0.54), (3.05, y + 0.54),
                                     arrowstyle="-|>", mutation_scale=11, linewidth=1.0, color=col))
        box(3.15, y + 0.25, 1.95, 0.58, right, "#ffffff", fs=7.8)
        ax.text(5.35, y + 0.54, delta, fontsize=7.1, color=MUTED, va="center")
        ax.plot([0.25, 7.4], [y - 0.05, y - 0.05], color=GREY, lw=0.7)

    ax.text(0.25, 0.42, "Held fixed throughout: split, augmentation, loss, optimiser "
                        "schedule, resolution, measurement code",
            fontsize=7.6, color=MUTED, va="center", style="italic")

    box(7.9, 4.85, 3.85, 1.75,
        "Recovered by correcting\nthe protocol\n82.2% of $D_0$ on NEU-Seg\n(P1 35.1% + P2 47.2%)",
        "#eef2f7", ec=SAM_A, fs=7.8)
    box(7.9, 2.85, 3.85, 1.55,
        "Residual: not removable\nby the protocol\n17.8% on NEU-Seg,\n96.1% on Magnetic-Tile",
        "#f7f8fa", ec=CNN_A, fs=7.8)
    box(7.9, 0.75, 3.85, 1.65,
        "$D_0 = R_{budget} + R_{adapt} + R_{residual}$\n\n"
        "every term re-measured\nunder one shared protocol",
        "#ffffff", fs=8.2)
    save(fig, "Fig1_decomposition_design")


# ---------------------------------------------------------------- Fig 2
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    panels = [
        ("a  NEU-Seg, 12 \u2192 24 ep",
         ["DP-SAM", "SAM-Full", "LR-ASPP", "DeepLabV3"],
         [75.37, 79.04, 81.95, 82.13], [79.15, 82.34, 83.39, 83.54],
         [3.78, 3.30, 1.44, 1.41], [SAM_A, SAM_A, CNN_A, CNN_A]),
        ("b  Magnetic-Tile, 15 \u2192 24 ep",
         ["DP-SAM", "SAM-Full", "LR-ASPP", "DeepLabV3"],
         [19.30, 19.69, 54.42, 27.64], [20.50, 23.35, 57.11, 37.20],
         [1.20, 3.66, 2.69, 9.56], [SAM_A, SAM_A, CNN_A, CNN_A]),
    ]
    for ax, (title, names, v0, v1, d, cols) in zip(axes, panels):
        x = range(len(names))
        ax.bar([i - 0.19 for i in x], v0, width=0.38, color=[c if False else "#ffffff" for c in cols],
               edgecolor=cols, hatch="//", linewidth=0.9, label="short budget", zorder=3)
        ax.bar([i + 0.19 for i in x], v1, width=0.38, color=cols, edgecolor=cols,
               linewidth=0.9, label="matched budget", zorder=3)
        for i, dd in enumerate(d):
            hi = max(v0[i], v1[i])
            ax.text(i, hi + (1.2 if max(v1) < 90 else 0.9), f"+{dd:.2f}", ha="center",
                    fontsize=7.6, color=INK, fontweight="bold" if dd >= 3.3 else "normal")
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, fontsize=7.6)
        ax.set_ylim(0, (max(v1) + 6) if max(v1) < 90 else 92)
        ax.set_ylabel("Test mIoU (%)", fontsize=8)
        ax.set_title(title, fontsize=8.6, loc="left", pad=6)
        ax.grid(axis="y", lw=0.4, color=GREY, zorder=0)
        ax.set_axisbelow(True)
        finish(ax)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.02))
    fig.tight_layout()
    save(fig, "Fig2_budget_sensitivity")


# ---------------------------------------------------------------- Fig 3
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    spec = [
        ("Reference: DeepLabV3-ResNet50\n$D_0$ = 6.76 mIoU",
         ["$D_0$  12 ep, frozen", "+P1  budget matched", "+P2  encoder unfrozen", "$R_{residual}$"],
         [-6.76, 2.37, 3.19, -1.20]),
        ("Reference: LR-ASPP-MobileNetV3\n$D_0$ = 6.58 mIoU",
         ["$D_0$  12 ep, frozen", "+P1  budget matched", "+P2  encoder unfrozen", "$R_{residual}$"],
         [-6.58, 2.23, 3.31, -1.05]),
    ]
    for ax, (title, labels, vals) in zip(axes, spec):
        deficits = [abs(v) for v in vals]          # deficit magnitude at each step
        cols = [SAM_A, SAM_B, SAM_B, CNN_A]
        xs = range(len(vals))
        for i, d in enumerate(deficits):
            ax.bar(i, d, color=cols[i], edgecolor="white", linewidth=0.6, width=0.62, zorder=3)
            ax.text(i, d + 0.22, f"{d:.2f}", ha="center", fontsize=7.8, color=INK)
        # recovery arrows between consecutive steps
        for i in (1, 2):
            ax.annotate("", xy=(i - 0.5, deficits[i] + 0.05),
                        xytext=(i - 0.5, deficits[i - 1] - 0.05),
                        arrowprops=dict(arrowstyle="-|>", lw=1.1, color=MUTED))
            ax.text(i - 0.5, deficits[i] + 1.35, f"\u2212{abs(vals[i]):.2f}",
                    fontsize=7.0, color=MUTED, ha="center")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=7.2)
        ax.tick_params(axis="x", labelrotation=18)
        for lb in ax.get_xticklabels():
            lb.set_ha("right")
        ax.set_ylim(-0.9, 8.4)
        ax.set_ylabel("Deficit (mIoU points)", fontsize=7.6)
        ax.set_title(title, fontsize=8.4, loc="left", pad=6)
        ax.grid(axis="y", lw=0.4, color=GREY, zorder=0)
        ax.set_axisbelow(True)
        finish(ax)
    fig.tight_layout()
    save(fig, "Fig3_deficit_decomposition")


# ---------------------------------------------------------------- Fig 4
def fig4():
    es = hist("A4_mt_budget/samfull_e24/result.json")
    noes = hist("A5_mt_lr/samfull_e24_noES/result.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))

    ax = axes[0]
    ax.plot([e["epoch"] for e in es], [e["mIoU"] for e in es], marker="o", ms=3.4, lw=1.2,
            color=CNN_A, mfc="white", label="patience 10 (halts at ep 16)")
    ax.plot([e["epoch"] for e in noes], [e["mIoU"] for e in noes], marker="o", ms=3.4, lw=1.4,
            color=SAM_A, label="budget exhausted (24 ep)")
    ax.axvspan(16, 24, color="#eef2f7", zorder=0)
    ax.annotate("stopped here\n18.13 mIoU", xy=(16, 16.17), xytext=(9.6, 22.2), fontsize=7.4,
                color=INK, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.8, color=MUTED))
    ax.annotate("best epoch 23\n26.00 mIoU", xy=(23, 26.00), xytext=(18.4, 27.6), fontsize=7.4,
                color=INK, ha="center", arrowprops=dict(arrowstyle="->", lw=0.8, color=MUTED))
    ax.annotate("unreached epochs", xy=(20, 29.2), fontsize=7.2, color=MUTED, ha="center")
    ax.set_xlim(0.5, 24.5)
    ax.set_ylim(13, 30)
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Validation mIoU (%)", fontsize=8)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")
    ax.grid(lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("a  Magnetic-Tile, SAM-Full", fontsize=8.6, loc="left", pad=6)
    finish(ax)

    ax = axes[1]
    runs = {
        "DP-SAM": "A3_epoch_budget/dpsam_e24/result.json",
        "SAM-Full": "A1_full_ft/sam_full_bb1e-4_e24/result.json",
        "DeepLabV3-R50": "A3_epoch_budget/deeplabv3_r50_e24/result.json",
        "LR-ASPP": "A3_epoch_budget/lraspp_mbv3_e24/result.json",
    }
    cols = [SAM_B, SAM_A, CNN_B, CNN_A]
    for (name, rel), c in zip(runs.items(), cols):
        h = hist(rel)
        ax.plot([e["epoch"] for e in h], [e["mIoU"] for e in h], lw=1.2, color=c, label=name)
        best = max(h, key=lambda e: e["mIoU"])
        ax.plot(best["epoch"], best["mIoU"], marker="o", ms=4.2, color=c)
    ax.set_xlim(0.5, 24.5)
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Validation mIoU (%)", fontsize=8)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")
    ax.grid(lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("b  NEU-Seg at a matched 24-epoch budget\n(dot = selected best epoch)",
                 fontsize=8.6, loc="left", pad=6)
    finish(ax)
    fig.tight_layout()
    save(fig, "Fig4_early_stopping_truncation")


# ---------------------------------------------------------------- Fig 5
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))

    ax = axes[0]
    sizes = [3267, 1840, 1073]
    res = [1.36, 18.42, 32.43]
    names = ["NEU-Seg", "GC10-DET", "Magnetic-Tile"]
    order = [2, 1, 0]
    ax.plot([sizes[i] for i in order], [res[i] for i in order], marker="o", ms=5, lw=1.2,
            color=SAM_A, zorder=3)
    for x, y, n in zip(sizes, res, names):
        ax.annotate(f"{n}\n{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=7.4, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(950, 4300)
    ax.set_ylim(-3, 40)
    ax.set_xticks(sizes)
    ax.set_xticklabels(["1,073", "1,840", "3,267"], fontsize=7.6)
    ax.minorticks_off()
    ax.set_xlabel("Total training images (log scale)", fontsize=8)
    ax.set_ylabel("Post-correction residual (mIoU)", fontsize=8)
    ax.grid(lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("a  Cross-dataset ordering", fontsize=8.6, loc="left", pad=6)
    finish(ax)

    ax = axes[1]
    frac = [5, 10, 25, 50, 100]
    dps = [53.32, 58.10, 65.56, 70.66, 75.37]
    dlv = [74.41, 78.14, 79.56, 81.02, 82.13]
    ax.plot(frac, dps, marker="s", ms=4, lw=1.2, color=SAM_A, label="DP-SAM")
    ax.plot(frac, dlv, marker="o", ms=4, lw=1.2, color=CNN_A, label="DeepLabV3-ResNet50")
    ax.fill_between(frac, dps, dlv, color=GREY, alpha=0.35, zorder=0)
    ax.text(28, 56.5, "deficit \u221221.09 \u2192 \u22126.76 mIoU", fontsize=7.6, color=INK, ha="center")
    ax.set_xlabel("Labelled training fraction (%)", fontsize=8)
    ax.set_ylabel("Test mIoU (%)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("b  Within-dataset label sweep (NEU-Seg)", fontsize=8.6, loc="left", pad=6)
    finish(ax)
    fig.tight_layout()
    save(fig, "Fig5_domain_ceiling")


# ---------------------------------------------------------------- Fig 6
def fig6():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    classes = ["Bg", "Blowhole", "Crack", "Break", "Fray", "Uneven"]
    lra = [98.93, 34.56, 50.21, 20.40, 69.91, 68.65]
    sf = [92.53, 15.92, 6.77, 4.57, 10.06, 10.28]
    x = range(len(classes))
    w = 0.38

    ax = axes[0]
    ax.bar([i - w / 2 for i in x], lra, width=w, color=CNN_A, label="LR-ASPP-MobileNetV3", zorder=3)
    ax.bar([i + w / 2 for i in x], sf, width=w, color=SAM_A, label="SAM-Full", zorder=3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(classes, fontsize=7.4, rotation=18, ha="right")
    ax.set_ylabel("IoU (%)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.grid(axis="y", lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("a  All classes, Magnetic-Tile (24 ep)", fontsize=8.6, loc="left", pad=6)
    finish(ax)

    ax = axes[1]
    x2 = range(1, len(classes))
    ax.bar([i - w / 2 for i in x2], lra[1:], width=w, color=CNN_A, zorder=3)
    ax.bar([i + w / 2 for i in x2], sf[1:], width=w, color=SAM_A, zorder=3)
    for i, a, b in zip(x2, lra[1:], sf[1:]):
        ax.text(i, max(a, b) + 2.4, f"\u2212{a-b:.1f}", ha="center", fontsize=7.2, color=MUTED)
    ax.set_xticks(list(x2))
    ax.set_xticklabels(classes[1:], fontsize=7.4, rotation=18, ha="right")
    ax.set_ylabel("IoU (%)", fontsize=8)
    ax.grid(axis="y", lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("b  Defect classes only (background omitted)", fontsize=8.6, loc="left", pad=6)
    finish(ax)
    fig.tight_layout()
    save(fig, "Fig6_per_class_residual")


# ---------------------------------------------------------------- Fig 7
def fig7():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))

    ax = axes[0]
    models = ["DP-SAM", "SAM-Full", "DeepLabV3-R50", "LR-ASPP"]
    s42 = [79.15, 82.34, 83.54, 83.39]
    s123 = [79.40, 81.62, 83.83, 83.30]
    for i, (a, b) in enumerate(zip(s42, s123)):
        ax.plot([a, b], [i, i], marker="o", ms=5, lw=1.6, color=SAM_A if i < 2 else CNN_A, zorder=3)
        lo, hi = min(a, b), max(a, b)
        ax.annotate(f"{lo:.2f}", (lo, i), textcoords="offset points",
                    xytext=(2, 8), fontsize=6.8, color=MUTED)
        ax.annotate(f"{hi:.2f}", (hi, i), textcoords="offset points",
                    xytext=(-2, -13), fontsize=6.8, color=MUTED, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(78, 85)
    ax.set_xlabel("Test mIoU (%)", fontsize=8)
    ax.grid(axis="x", lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("a  mIoU at two seeds (NEU-Seg, 24 ep)", fontsize=8.6, loc="left", pad=6)
    finish(ax, labels_off=("left",))

    ax = axes[1]
    labels = ["DP-SAM\nNEU", "SAM-Full\nNEU", "DP-SAM\nMT", "LR-ASPP\nMT"]
    pairs = [(44.67, 36.35), (34.20, 34.42), None, (73.91, 94.52)]
    cols = [SAM_B, SAM_A, SAM_B, CNN_A]
    for i, ((lb, pr, c)) in enumerate(zip(labels, pairs, cols)):
        if pr is None:
            continue
        a, b = pr
        ax.plot([a, b], [i, i], marker="o", ms=5, lw=1.6, color=c, zorder=3)
        ax.text(max(a, b) + 1.6, i, f"spread {abs(a-b):.2f} px", fontsize=6.8,
                color=MUTED, va="center")
    ax.plot([12.54, 12.76], [4.6, 4.6], marker="D", ms=5, lw=1.8, color="#7a3f9d", zorder=4)
    ax.text(14.4, 4.6, "paired \u0394 = 12.65 \u00b1 0.16 px", fontsize=7.0, color="#7a3f9d",
            va="center")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_ylim(5.2, -0.6)
    ax.set_xlim(0, 125)
    ax.set_xlabel("HD95 (px)", fontsize=8)
    ax.grid(axis="x", lw=0.4, color=GREY, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("b  HD95: single-model spread vs paired difference", fontsize=8.6,
                 loc="left", pad=6)
    finish(ax, labels_off=("left",))
    fig.tight_layout()
    save(fig, "Fig7_variance_structure")


if __name__ == "__main__":
    print("Writing figures to", OUT)
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        fn()
    print("done")
