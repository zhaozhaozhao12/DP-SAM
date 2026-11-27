# -*- coding: utf-8 -*-
"""
生成 NEU-Seg 格式的合成数据集，用于端到端验证训练/评估/推理链路。

**仅用于跑通流程**，不代表任何真实缺陷分布。真实实验请使用公开数据集。

用法：
    python tools/make_dummy_dataset.py --out data/NEU-Seg --num 60 --size 200
    python tools/train.py --data-root data/NEU-Seg --image-size 128 --epochs 2
"""

import argparse
import os

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dpsam.data.preprocess import imwrite  # noqa: E402


def make_sample(rng, size: int, cls: int):
    """按缺陷类别生成一幅灰度图与对应的像素级标注。"""
    img = rng.normal(0.45, 0.05, (size, size)).astype(np.float32)
    # 叠加低频光照不均，模拟金属表面的成像特点
    yy, xx = np.mgrid[0:size, 0:size]
    img += 0.12 * np.sin(xx / size * np.pi * 1.5) * np.cos(yy / size * np.pi)
    mask = np.zeros((size, size), dtype=np.uint8)

    if cls == 1:        # 夹杂：小团块状
        for _ in range(rng.integers(2, 5)):
            cy, cx = rng.integers(10, size - 10, 2)
            r = rng.integers(3, 9)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
            img[m] += rng.uniform(0.15, 0.35)
            mask[m] = 1
    elif cls == 2:      # 补丁：大面积区域
        y0, x0 = rng.integers(0, size // 2, 2)
        h, w = rng.integers(size // 3, size // 2, 2)
        m = np.zeros((size, size), bool)
        m[y0:y0 + h, x0:x0 + w] = True
        img[m] += rng.uniform(0.1, 0.25)
        mask[m] = 2
    elif cls == 3:      # 划痕：细长条带（论文中最难分割、也最能体现边界损失价值）
        for _ in range(rng.integers(1, 3)):
            y0 = rng.integers(5, size - 5)
            x0, x1 = np.sort(rng.integers(5, size - 5, 2))
            if x1 - x0 < 20:
                x1 = min(size - 5, x0 + 20)
            width = rng.integers(1, 3)          # 宽度仅 1~2 像素
            ang = rng.uniform(-0.35, 0.35)
            for x in range(x0, x1):
                y = int(y0 + (x - x0) * ang)
                y = int(np.clip(y, 0, size - 1))
                sl = slice(max(0, y), min(size, y + width))
                img[sl, max(0, x - 1):x + 2] += rng.uniform(0.2, 0.4)
                mask[sl, max(0, x - 1):x + 2] = 3
    return np.clip(img, 0, 1), mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/NEU-Seg")
    ap.add_argument("--num", type=int, default=90)
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    img_dir = os.path.join(args.out, "images")
    msk_dir = os.path.join(args.out, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)

    names = []
    for i in range(args.num):
        cls = int(i % 4)                        # 0 背景 / 1 夹杂 / 2 补丁 / 3 划痕
        img, mask = make_sample(rng, args.size, cls)
        name = f"defect_{i:04d}"
        imwrite(os.path.join(img_dir, name + ".png"), (img * 255).astype(np.uint8))
        imwrite(os.path.join(msk_dir, name + ".png"), mask)
        names.append(name)

    # 8:1:1 划分（论文 3.1）
    idx = list(range(len(names)))
    rng.shuffle(idx)
    ntr, nva = int(len(idx) * 0.8), int(len(idx) * 0.1)
    groups = {"train": idx[:ntr], "val": idx[ntr:ntr + nva], "test": idx[ntr + nva:]}
    split_dir = os.path.join(args.out, "ImageSets", "Segmentation")
    os.makedirs(split_dir, exist_ok=True)
    for g, ids in groups.items():
        with open(os.path.join(split_dir, f"{g}.txt"), "w", encoding="utf-8") as f:
            for j in ids:
                f.write(names[j] + "\n")

    print(f"[Data] 已生成 {args.num} 幅合成样本 -> {args.out}")
    for g, ids in groups.items():
        print(f"  {g}: {len(ids)}")


if __name__ == "__main__":
    main()
