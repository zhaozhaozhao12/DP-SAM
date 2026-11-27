# -*- coding: utf-8 -*-
"""结果可视化：生成论文图 2 风格的“原图—真值—预测”三联图，以及显著性图/提示点。"""

import os
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    _HAS_PLT = True
except Exception:  # matplotlib 缺失时仅禁用画图，不影响训练
    _HAS_PLT = False


# 常见中文字体候选，按平台依次尝试；都找不到则退回默认字体（中文会显示为方块）
_CJK_FONTS = ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
              "Source Han Sans SC", "WenQuanYi Zen Hei", "PingFang SC",
              "Heiti SC", "Arial Unicode MS"]


def _setup_cjk_font():
    if not _HAS_PLT:
        return
    try:
        available = {f.name for f in font_manager.fontManager.ttflist}
        for name in _CJK_FONTS:
            if name in available:
                plt.rcParams["font.sans-serif"] = [name]
                break
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


_setup_cjk_font()


# 论文 3.1：NEU-Seg 三类缺陷配色（背景透明、夹杂、补丁、划痕）
PALETTE = np.array([
    [0, 0, 0],        # 背景
    [220, 60, 60],    # 夹杂 inclusion
    [60, 140, 220],   # 补丁 patch
    [250, 190, 40],   # 划痕 scratch
], dtype=np.uint8)


def colorize_mask(mask: np.ndarray, palette: np.ndarray = PALETTE) -> np.ndarray:
    """把 H×W 的类别索引图渲染为 RGB 伪彩图。"""
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(palette)):
        out[mask == c] = palette[c]
    return out


def overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """把伪彩掩膜叠加到灰度图上。"""
    if image.ndim == 2:
        base = np.stack([image] * 3, axis=-1)
    else:
        base = image
    base = base.astype(np.float32)
    if base.max() > 1.5:
        base = base / 255.0
    color = colorize_mask(mask).astype(np.float32) / 255.0
    keep = (mask > 0)[..., None]
    out = base * (1 - alpha * keep) + color * (alpha * keep)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def save_triplet(save_path: str, image: np.ndarray, gt: np.ndarray,
                 pred: np.ndarray, saliency: np.ndarray = None,
                 points=None, dpi: int = 150):
    """原图 / 真值 / 预测（可选：显著性图与自动提示点）。"""
    if not _HAS_PLT:
        return None
    n = 3 + int(saliency is not None)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.4))
    axes[0].imshow(image, cmap="gray"); axes[0].set_title("原图")
    axes[1].imshow(overlay(image, gt)); axes[1].set_title("真值")
    axes[2].imshow(overlay(image, pred)); axes[2].set_title("DP-SAM 预测")
    if saliency is not None:
        axes[3].imshow(saliency, cmap="jet"); axes[3].set_title("DPG 显著性 + 提示点")
        if points is not None:
            pos, neg = points
            if len(pos):
                axes[3].scatter(pos[:, 0], pos[:, 1], c="lime", s=22, marker="o",
                                edgecolors="k", linewidths=0.4)
            if len(neg):
                axes[3].scatter(neg[:, 0], neg[:, 1], c="red", s=22, marker="x")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path
