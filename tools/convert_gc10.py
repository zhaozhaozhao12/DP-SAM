# -*- coding: utf-8 -*-
"""
GC10-DET 框级标注 → 像素级掩膜（论文 3.1 的标注补充环节）
=============================================================================
论文 3.1：GC10-DET 原始标注为矩形框级别，本文抽取部分图像补充像素级标注用于评估。

本脚本把常见的 VOC XML / YOLO txt 框标注转换为“框内填充”的粗掩膜。
注意：框内填充只包含背景纹理，属于**弱标注**，精度低于人工逐像素勾画。
论文 3.9 也明确指出该数据集的像素级标注存在主观性，宜采用多人交叉标注
并报告标注者间一致性。若条件允许，建议在框内再做一次显著性/阈值细化。

用法：
    python tools/convert_gc10.py --images gc10/images --annos gc10/annotations \
                                 --format yolo --out gc10/masks
"""

import argparse
import os
import xml.etree.ElementTree as ET

import numpy as np

from dpsam.data.preprocess import imread, imwrite  # noqa: E402


def parse_yolo(txt_path, img_h, img_w):
    """YOLO 格式：class cx cy w h（全部归一化）。"""
    boxes = []
    if not os.path.isfile(txt_path):
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0])) + 1                 # +1：0 号留给背景
            cx, cy, bw, bh = map(float, parts[1:5])
            x0 = int((cx - bw / 2) * img_w)
            y0 = int((cy - bh / 2) * img_h)
            x1 = int((cx + bw / 2) * img_w)
            y1 = int((cy + bh / 2) * img_h)
            boxes.append((c, max(0, x0), max(0, y0), min(img_w, x1), min(img_h, y1)))
    return boxes


def parse_voc(xml_path):
    """VOC 格式：返回 [(class, xmin, ymin, xmax, ymax), ...]"""
    boxes = []
    if not os.path.isfile(xml_path):
        return boxes
    root = ET.parse(xml_path).getroot()
    for obj in root.iter("object"):
        name = obj.findtext("name", "0")
        try:
            c = int(name) + 1
        except ValueError:
            c = 1
        bb = obj.find("bbox") or obj.find("bndbox")
        if bb is None:
            continue
        def g(tag):
            el = bb.find(tag)
            return int(float(el.text)) if el is not None else 0
        boxes.append((c, g("xmin"), g("ymin"), g("xmax"), g("ymax")))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=str, required=True)
    ap.add_argument("--annos", type=str, required=True)
    ap.add_argument("--format", type=str, default="yolo", choices=["yolo", "voc"])
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--refine", action="store_true",
                    help="对框内区域做 Otsu 阈值细化，得到更贴近缺陷形状的掩膜")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    n_defect = 0
    for fn in sorted(os.listdir(args.images)):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        stem = os.path.splitext(fn)[0]
        img = imread(os.path.join(args.images, fn), grayscale=True)
        h, w = img.shape
        mask = np.zeros((h, w), dtype=np.uint8)

        if args.format == "yolo":
            boxes = parse_yolo(os.path.join(args.annos, stem + ".txt"), h, w)
        else:
            boxes = parse_voc(os.path.join(args.annos, stem + ".xml"))

        for c, x0, y0, x1, y1 in boxes:
            if x1 <= x0 or y1 <= y0:
                continue
            region = img[y0:y1, x0:x1]
            if args.refine and region.size > 4:
                # Otsu 细化：框内取偏离背景均值较大的像素
                thr = (region.min() + region.max()) / 2.0
                hi = region > thr
                lo = region <= thr
                # 前景取占比更少的一侧（缺陷通常面积更小）
                fg = hi if hi.sum() <= lo.sum() else lo
                sub = np.where(fg, c, 0).astype(np.uint8)
            else:
                sub = np.full((y1 - y0, x1 - x0), c, dtype=np.uint8)
            mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], sub)
        if (mask > 0).any():
            n_defect += 1
        imwrite(os.path.join(args.out, stem + ".png"), mask)

    print(f"[GC10] 转换完成 -> {args.out}（含缺陷样本 {n_defect} 幅）")
    print("提示：框内填充为弱标注，建议人工复核或做多人交叉标注（论文 3.9）。")


if __name__ == "__main__":
    main()
