# -*- coding: utf-8 -*-
"""
单张/批量图像推理：输出掩膜、叠加图与缺陷几何量。
论文 0 引言指出：缺陷的面积、长度、宽高比、走向等几何量是判定工件是否报废、
评估工艺参数偏移方向的直接依据，因此本脚本额外输出这些量。

用法：
    python tools/predict.py --input image.jpg --sam-ckpt weights/sam_vit_b.pth \
                            --ckpt outputs/neu_seg/best.pth --output result.png
    python tools/predict.py --input_dir dir/ --output_dir out/
"""

import argparse
import glob
import os

import numpy as np
import torch

from _common import add_common_args, make_config, make_model, parse_overrides  # noqa: E402
from dpsam.data.preprocess import imread, imwrite                             # noqa: E402
from dpsam.utils.visualize import overlay                                     # noqa: E402


def geometry_stats(mask: np.ndarray) -> dict:
    """计算缺陷的几何量（面积占比、长宽、宽高比、主轴走向）。"""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return {"area": 0, "ratio": 0.0, "length": 0, "width": 0,
                "aspect": 0.0, "orientation": 0.0}
    area = len(xs)
    ratio = area / mask.size
    # 主轴方向由二阶矩给出，用于刻画划痕走向
    cx, cy = xs.mean(), ys.mean()
    dx, dy = xs - cx, ys - cy
    cov = np.array([[dx @ dx, dx @ dy], [dx @ dy, dy @ dy]]) / max(area, 1)
    vals, vecs = np.linalg.eigh(cov)
    major = vecs[:, np.argmax(vals)]
    orientation = float(np.degrees(np.arctan2(major[1], major[0])))
    # 用主轴投影长度 / 面积 近似长与宽
    proj = dx * major[0] + dy * major[1]
    perp = -dx * major[1] + dy * major[0]
    length = float(proj.max() - proj.min()) if area > 1 else 1.0
    width = float(area / max(length, 1.0))
    return {
        "area": int(area), "ratio": float(ratio),
        "length": round(length, 2), "width": round(width, 2),
        "aspect": round(float(length / max(width, 1e-6)), 2),
        "orientation": round(orientation, 1),
    }


@torch.no_grad()
def predict_one(model, cfg, img_path: str, device, output: str = None):
    img = imread(img_path, grayscale=True)
    x = torch.from_numpy(img).float()[None, None].to(device)
    out = model(x, target_size=img.shape[-2:])
    pred = out["pred"][0].cpu().numpy().astype(np.uint8)

    stats = {}
    for c in range(1, model.num_classes):
        s = geometry_stats((pred == c))
        if s["area"] > 0:
            stats[f"class_{c}"] = s
    if output:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        imwrite(output, overlay((img * 255).astype(np.uint8), pred.astype(np.int64)))
    return pred, stats, out


def main():
    p = argparse.ArgumentParser("DP-SAM 推理")
    add_common_args(p)
    p.add_argument("--input", type=str, default="")
    p.add_argument("--input_dir", type=str, default="")
    p.add_argument("--output", type=str, default="outputs/pred.png")
    p.add_argument("--output_dir", type=str, default="outputs/preds")
    args, unknown = p.parse_known_args()

    cfg = make_config(args, parse_overrides(unknown))
    model, device = make_model(cfg, ckpt=args.ckpt)
    model.eval()

    files = ([args.input] if args.input else
             sorted(glob.glob(os.path.join(args.input_dir, "*.*"))))
    files = [f for f in files if f.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))]
    assert files, "未找到待推理图像"

    for f in files:
        out_path = args.output if len(files) == 1 else \
            os.path.join(args.output_dir, os.path.basename(f))
        _, stats, _ = predict_one(model, cfg, f, device, out_path)
        print(f"{os.path.basename(f)} -> {out_path}")
        for k, v in stats.items():
            print(f"   {k}: 面积 {v['area']} px ({v['ratio']*100:.2f}%), "
                  f"长 {v['length']} 宽 {v['width']}, 长宽比 {v['aspect']}, "
                  f"走向 {v['orientation']}°")


if __name__ == "__main__":
    main()
