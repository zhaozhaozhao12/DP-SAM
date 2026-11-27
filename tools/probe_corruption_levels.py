# -*- coding: utf-8 -*-
"""
阶段 0-5：退化档位探查（验证假设 A3）
=============================================================================
要回答的问题只有一个：**I-2 / I-3 / I-4 设定的退化档位，是否落在训练时
数据增强的覆盖范围内？** 落在范围内，模型已经见过这类扰动，退化效应会被
系统性低估，实验就会得出「模型对成像退化很鲁棒」的假象。

训练增强的实际取值 —— 取自 E2_baseline 的 run_config.json，
即**训练时真正生效的值**，而不是 configs/default.py 里的默认值：
    brightness    加性  U(-0.2, +0.2)   → ±0.2×255 ≈ ±51 灰度
    contrast      乘性  U(0.8, 1.2)
    gauss_noise   N(0, 0.02)，概率 0.5  → σ ≈ 5.1 灰度

注：configs/default.py 的默认值为 0.3，但主对比实验通过
``--data.brightness=0.2`` 覆盖过，与论文 §4.4 写的 ±0.2 一致。

输出：每个算子每个档位在真实图像上的 PSNR / SNR / SSIM，
以及「该档位强度 ÷ 训练增强强度」的比值。比值 < 1 意味着档位偏弱。

用法：
    python tools/probe_corruption_levels.py --n 60
"""

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dpsam.data.corruptions import (CORRUPTIONS, apply_corruption,  # noqa: E402
                                   psnr, quality_report, snr, ssim)

# 训练增强强度（[0,1] 域），用于判断档位是否落在分布内。
# 取自 outputs/paper/E2_baseline/*/run_config.json 中训练时真正生效的值
# （data.brightness=0.2、data.contrast=0.2），与论文 §4.4 的 ±0.2 一致。
# 不要用 configs/default.py 的默认值 0.3 —— 那是未覆盖时的缺省。
TRAIN_AUG = {
    "brightness": 0.2,      # 加性 ±0.2
    "contrast": 0.2,        # 乘性 ±0.2
    "gaussian_noise": 0.02,  # σ
}

DATA_ROOTS = {
    "NEU-Seg": "data/NEU-Seg/images",
    "Magnetic-Tile": None,     # 目录结构不同，单独处理
    "GC10-DET": "data/GC10-DET/images",
}


def _load_images(dataset, n):
    """取 n 张真实测试图，返回 [(key, float32[H,W]∈[0,1]), ...]。"""
    root = DATA_ROOTS.get(dataset)
    if dataset == "Magnetic-Tile":
        hits = sorted(glob.glob("data/Magnetic-Tile/*/Imgs/*.jpg"))
        hits += sorted(glob.glob("data/Magnetic-Tile/*/Imgs/*.png"))
    elif root:
        hits = sorted(glob.glob(os.path.join(root, "*.jpg")))
        hits += sorted(glob.glob(os.path.join(root, "*.png")))
        hits += sorted(glob.glob(os.path.join(root, "*.bmp")))
    else:
        return []
    if not hits:
        return []
    step = max(1, len(hits) // n)
    picks = hits[::step][:n]
    out = []
    import cv2
    for p in picks:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        out.append((os.path.basename(p), img.astype(np.float32) / 255.0))
    return out


def main():
    ap = argparse.ArgumentParser("退化档位探查")
    ap.add_argument("--n", type=int, default=60, help="每个数据集采样的图像数")
    ap.add_argument("--dataset", type=str, default="NEU-Seg")
    ap.add_argument("--out", type=str, default="outputs/paper/probe_levels.json")
    args = ap.parse_args()

    imgs = _load_images(args.dataset, args.n)
    if not imgs:
        print(f"[!] 未能在 data/{args.dataset} 下读到图像，请检查路径")
        return 1

    print("=" * 92)
    print(f"退化档位探查 — 数据集 {args.dataset}，样本 {len(imgs)} 张")
    print("=" * 92)
    print("参考：训练增强 brightness 加性 ±0.3、contrast 乘性 ±0.3、高斯噪声 σ=0.02")
    print()

    report = {"dataset": args.dataset, "n_images": len(imgs), "levels": {}}

    for name, meta in CORRUPTIONS.items():
        print(f"\n--- {name} ---")
        print(f"  {'等级':>10} | {'PSNR(dB)':>9} | {'SNR(dB)':>8} | {'SSIM':>7} | 相对训练增强强度")
        print("  " + "-" * 74)
        rows = []
        for lv in meta["levels"]:
            P, S, Q = [], [], []
            for key, im in imgs:
                deg = apply_corruption(im, name, lv, key)
                P.append(psnr(im, deg))
                S.append(snr(im, deg))
                Q.append(ssim(im, deg))
            p_m, s_m, q_m = float(np.mean(P)), float(np.mean(S)), float(np.mean(Q))

            # 相对强度：本档位偏离基准的幅度 ÷ 训练增强幅度
            rel = _relative_strength(name, lv, imgs)
            flag = ""
            if rel is not None:
                if rel < 1.0:
                    flag = f"  ← 弱于训练增强 ({rel:.2f}×)"
                elif rel < 1.5:
                    flag = f"  ← 与训练增强相当 ({rel:.2f}×)"
                else:
                    flag = f"  ({rel:.2f}×)"
            pinf = "∞" if np.isinf(p_m) else f"{p_m:.2f}"
            sinf = "∞" if np.isinf(s_m) else f"{s_m:.2f}"
            print(f"  {str(lv):>10} | {pinf:>9} | {sinf:>8} | {q_m:.4f} |{flag}")
            rows.append({"level": lv, "PSNR": None if np.isinf(p_m) else round(p_m, 3),
                         "SNR": None if np.isinf(s_m) else round(s_m, 3),
                         "SSIM": round(q_m, 5), "rel_to_train_aug": rel})
        report["levels"][name] = rows

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] 探查结果已写入 {args.out}")
    return 0


def _relative_strength(name, level, imgs):
    """
    估算某档位相对训练增强的强度倍数。

    brightness / contrast 的训练增强是在 [0,1] 域定义的，本模块的算子在
    uint8 域，因此要换算到同一尺度再比。
    """
    if name == "illumination":
        # 与训练增强同构（同为加性），直接取比值即可。
        # ±0.30 处比值恰为 1.0，即训练增强的覆盖边界。
        return abs(float(level)) / TRAIN_AUG["brightness"]
    if name == "brightness":
        # 训练增强是**加性** ±0.3；本算子是**乘性** α。
        # 对均值 μ 的图，α 引起的绝对变化 ≈ μ·|1-α|（[0,1] 域）。
        mu = float(np.mean([im.mean() for _, im in imgs]))
        return abs(1.0 - float(level)) * mu / TRAIN_AUG["brightness"]
    if name == "contrast":
        return abs(1.0 - float(level)) / TRAIN_AUG["contrast"]
    if name == "gaussian_noise":
        # 算子 σ 以 0–255 计，训练增强 σ=0.02 是 [0,1] 域
        return (float(level) / 255.0) / TRAIN_AUG["gaussian_noise"]
    return None   # gamma / jpeg / bitdepth / salt_pepper / stripe 训练时未覆盖


if __name__ == "__main__":
    sys.exit(main())
