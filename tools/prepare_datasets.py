# -*- coding: utf-8 -*-
"""
统一数据准备脚本（tools/prepare_datasets.py）
=============================================================================
把三个公开金属表面缺陷数据集从「原始发布格式」转换为 DP-SAM 的统一格式，
使 dpsam/data/datasets.py 只需面对一种目录结构，降低后续维护成本。

统一目标格式
-----------------------------------------------------------------------------
    data/<Dataset>/
        images/<stem>.jpg              原图（灰度或 RGB 均可，训练时转灰度）
        masks/<stem>.png               单通道 uint8，像素值 = 类别索引
        ImageSets/Segmentation/
            train.txt / val.txt / test.txt     每行一个 <stem>，不含扩展名

各数据集来源与处理方式
-----------------------------------------------------------------------------
1. NEU-Seg（东北大学热轧钢带，4470 张 200×200）
   源：images/{training,test}/*.jpg  +  annotations/{training,test}/*.png
   标注：掩膜像素值已是类别索引 0=背景 1=夹杂 2=补丁 3=划痕，直接沿用。
   划分：沿用官方 training/test；再把 training 按 9:1 拆出验证集。

2. Magnetic-Tile（中科院自动化所磁瓦，1344 张，尺寸不一）
   源：MT_<类别>/Imgs/*.jpg（原图）与同名 .png（该类的二值掩膜，255=缺陷）
   标注：按所属目录把二值掩膜映射为类别索引（见 MT_CLASS_IDS），
         「MT_Free」为无缺陷样本，整图标记为背景 0。
   划分：按类别分层随机划分 8:1:1，避免验证集被无缺陷样本主导。

3. GC10-DET（金属板材，2306 张 2048×1000，VOC 格式）
   源：VOC2007/JPEGImages/*.jpg + VOC2007/Annotations/*.xml
   标注：官方只提供**框级**标注，没有像素级掩膜。
        本脚本把每个 <bndbox> 填充为矩形，生成**框级派生的伪分割标签**。
        ⚠ 该标签是缺陷外接矩形的近似，与 NEU-Seg / Magnetic-Tile 的真实
          像素级标注精度不同，报告结论中须单独说明。
   划分：按类别分层随机划分 8:1:1。

用法
-----------------------------------------------------------------------------
    python tools/prepare_datasets.py --all
    python tools/prepare_datasets.py --dataset NEU-Seg
    python tools/prepare_datasets.py --dataset GC10-DET --long-side 1024
"""

import argparse
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np

# 让脚本既能 `python tools/xxx.py` 直接运行，也能作为模块导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RAW_ROOT = os.path.join("data", "_raw", "extracted")
OUT_ROOT = "data"


# ----------------------------------------------------------------------------
# 数据集元信息：类别顺序必须与 configs 中的 num_classes 一致
# ----------------------------------------------------------------------------
DATASET_SPECS = {
    "NEU-Seg": {
        "num_classes": 4,
        "class_names": ["background", "inclusion", "patch", "scratch"],
        "source": "NEU_Seg/NEU_Seg-main",
    },
    "Magnetic-Tile": {
        "num_classes": 6,
        "class_names": ["background", "blowhole", "break", "crack", "fray", "uneven"],
        "source": "MagneticTile/Magnetic-tile-defect-datasets.-master",
    },
    "GC10-DET": {
        "num_classes": 11,
        "class_names": [
            "background", "crease", "crescent_gap", "inclusion", "oil_spot",
            "punching_hole", "rolled_pit", "silk_spot", "waist_folding",
            "water_spot", "welding_line",
        ],
        "source": "GC10DET/GC10-DET-VOC-main/VOC2007",
    },
}

# 磁瓦：目录名 -> 类别索引（MT_Free 为无缺陷，标记为背景 0）
MT_CLASS_IDS = {
    "MT_Free": 0, "MT_Blowhole": 1, "MT_Break": 2,
    "MT_Crack": 3, "MT_Fray": 4, "MT_Uneven": 5,
}

# GC10：文件名前缀 -> 类别索引（与 DATASET_SPECS 的 class_names 顺序一致）
GC10_CLASS_IDS = {
    "crease": 1, "crescent_gap": 2, "inclusion": 3, "oil_spot": 4,
    "punching_hole": 5, "rolled_pit": 6, "silk_spot": 7,
    "waist folding": 8, "water_spot": 9, "welding_line": 10,
}


# ----------------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------------
def _imread(path, grayscale=True):
    """读取图像；失败时抛出异常而不是静默返回 None，避免生成空样本。"""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(path, flag)
    if img is None:
        raise IOError(f"无法读取图像: {path}")
    return img


def _resize_keep_ratio(img, long_side, interp=cv2.INTER_AREA):
    """把图像最长边缩放到 long_side（保持长宽比）；long_side<=0 表示不缩放。"""
    if long_side <= 0:
        return img
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=interp)


def _write_split(out_dir, stem_groups):
    """把 {split: [stem, ...]} 写入 ImageSets/Segmentation/<split>.txt。"""
    split_dir = os.path.join(out_dir, "ImageSets", "Segmentation")
    os.makedirs(split_dir, exist_ok=True)
    for split, stems in stem_groups.items():
        with open(os.path.join(split_dir, f"{split}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(stems)) + "\n")


def _stratified_split(items, ratios=(0.8, 0.1, 0.1), seed=42):
    """
    按类别分层划分，保证每个类别在 train/val/test 中占比一致。

    Args:
        items: [(stem, class_id), ...]
        ratios: (train, val, test) 比例之和应为 1
    Returns:
        {"train": [...], "val": [...], "test": [...]}   元素为 stem
    """
    by_cls = defaultdict(list)
    for stem, cid in items:
        by_cls[cid].append(stem)

    rng = random.Random(seed)
    groups = {"train": [], "val": [], "test": []}
    for cid in sorted(by_cls):
        stems = sorted(by_cls[cid])
        rng.shuffle(stems)
        n = len(stems)
        n_tr, n_va = int(n * ratios[0]), int(n * ratios[1])
        groups["train"] += stems[:n_tr]
        groups["val"] += stems[n_tr:n_tr + n_va]
        groups["test"] += stems[n_tr + n_va:]
    return groups


def _save_pair(out_dir, stem, image, mask):
    """写入一对图像/掩膜。掩膜以 PNG 单通道保存，像素值即类别索引。"""
    img_dir = os.path.join(out_dir, "images")
    msk_dir = os.path.join(out_dir, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)
    cv2.imwrite(os.path.join(img_dir, f"{stem}.jpg"), image,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(os.path.join(msk_dir, f"{stem}.png"), mask.astype(np.uint8))


# ----------------------------------------------------------------------------
# 1. NEU-Seg
# ----------------------------------------------------------------------------
def prepare_neu_seg(long_side=0, seed=42):
    spec = DATASET_SPECS["NEU-Seg"]
    src = os.path.join(RAW_ROOT, *spec["source"].split("/"))
    out = os.path.join(OUT_ROOT, "NEU-Seg")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"未找到 NEU-Seg 原始数据: {src}")

    img_dir, msk_dir = os.path.join(src, "images"), os.path.join(src, "annotations")
    pairs = []          # [(stem, split)]
    for split_src, split_dst in (("training", "train"), ("test", "test")):
        d = os.path.join(img_dir, split_src)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            img = _imread(os.path.join(d, name), grayscale=False)
            img = _resize_keep_ratio(img, long_side)
            msk = _imread(os.path.join(msk_dir, split_src, f"{stem}.png"))
            # 掩膜必须与原图同尺寸，否则逐像素监督会错位
            if msk.shape[:2] != img.shape[:2]:
                msk = cv2.resize(msk, (img.shape[1], img.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
            _save_pair(out, stem, img, msk)
            pairs.append((stem, split_dst))

    # 官方 test 独立保留；training 再拆出 10% 作验证集
    train_stems = [s for s, sp in pairs if sp == "train"]
    test_stems = [s for s, sp in pairs if sp == "test"]
    random.Random(seed).shuffle(train_stems)
    n_val = max(1, int(len(train_stems) * 0.1))
    _write_split(out, {"train": train_stems[n_val:],
                       "val": train_stems[:n_val],
                       "test": test_stems})
    print(f"[NEU-Seg] 转换完成 → {out}  共 {len(pairs)} 张 "
          f"(train {len(train_stems) - n_val} / val {n_val} / test {len(test_stems)})")
    return out


# ----------------------------------------------------------------------------
# 2. Magnetic-Tile
# ----------------------------------------------------------------------------
def prepare_magnetic_tile(long_side=0, seed=42):
    spec = DATASET_SPECS["Magnetic-Tile"]
    src = os.path.join(RAW_ROOT, *spec["source"].split("/"))
    out = os.path.join(OUT_ROOT, "Magnetic-Tile")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"未找到 Magnetic-Tile 原始数据: {src}")

    items = []          # [(stem, class_id)]
    for cls_dir_name in sorted(os.listdir(src)):
        cls_path = os.path.join(src, cls_dir_name)
        if not os.path.isdir(cls_path) or cls_dir_name not in MT_CLASS_IDS:
            continue
        cid = MT_CLASS_IDS[cls_dir_name]
        imgs_dir = os.path.join(cls_path, "Imgs")
        if not os.path.isdir(imgs_dir):
            continue
        for name in sorted(os.listdir(imgs_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".jpg", ".jpeg"):
                continue
            img = _imread(os.path.join(imgs_dir, name), grayscale=False)
            img = _resize_keep_ratio(img, long_side)

            msk_path = os.path.join(imgs_dir, f"{stem}.png")
            if os.path.isfile(msk_path):
                msk = _imread(msk_path)
                if msk.shape[:2] != img.shape[:2]:
                    msk = cv2.resize(msk, (img.shape[1], img.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
                # 二值掩膜（0/255）→ 该类索引；无缺陷样本按背景处理
                fg = (msk > 127)
                label = np.zeros(img.shape[:2], dtype=np.uint8)
                if cid > 0:
                    label[fg] = cid
            else:
                # 缺掩膜时退化为全背景，保证样本可用但训练时无正样本
                label = np.zeros(img.shape[:2], dtype=np.uint8)

            # 不同类别目录下可能存在同名文件，用类名前缀保证 stem 唯一
            uniq_stem = f"{cls_dir_name.replace('MT_', '').lower()}_{stem}"
            _save_pair(out, uniq_stem, img, label)
            items.append((uniq_stem, cid))

    groups = _stratified_split(items, ratios=(0.8, 0.1, 0.1), seed=seed)
    _write_split(out, groups)
    print(f"[Magnetic-Tile] 转换完成 → {out}  共 {len(items)} 张 "
          f"(train {len(groups['train'])} / val {len(groups['val'])} / "
          f"test {len(groups['test'])})")
    return out


# ----------------------------------------------------------------------------
# 3. GC10-DET（框级标注 → 伪分割掩膜）
# ----------------------------------------------------------------------------
def _parse_voc_xml(xml_path):
    """解析 VOC 标注，返回 [(class_name, xmin, ymin, xmax, ymax), ...]。"""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            box = (name,
                   int(float(bb.findtext("xmin"))), int(float(bb.findtext("ymin"))),
                   int(float(bb.findtext("xmax"))), int(float(bb.findtext("ymax"))))
        except (TypeError, ValueError):
            continue
        boxes.append(box)
    return boxes


def prepare_gc10(long_side=1024, seed=42):
    spec = DATASET_SPECS["GC10-DET"]
    src = os.path.join(RAW_ROOT, *spec["source"].split("/"))
    out = os.path.join(OUT_ROOT, "GC10-DET")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"未找到 GC10-DET 原始数据: {src}")

    img_dir = os.path.join(src, "JPEGImages")
    ann_dir = os.path.join(src, "Annotations")
    items = []
    for name in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg"):
            continue
        img_path = os.path.join(img_dir, name)
        img = _imread(img_path, grayscale=False)
        scale = 1.0
        if long_side > 0:
            h, w = img.shape[:2]
            scale = min(1.0, long_side / max(h, w))
            img = _resize_keep_ratio(img, long_side)

        label = np.zeros(img.shape[:2], dtype=np.uint8)
        xml_path = os.path.join(ann_dir, f"{stem}.xml")
        if os.path.isfile(xml_path):
            # 文件名前缀（第一个 "_img_" 之前）即缺陷类别
            prefix = stem.rsplit("_img_", 1)[0]
            cid = GC10_CLASS_IDS.get(prefix, 0)
            for _, xmin, ymin, xmax, ymax in _parse_voc_xml(xml_path):
                if cid == 0:
                    continue
                # bbox 坐标按缩放比例换算到缩放后的图像
                x1 = max(0, int(round(xmin * scale)))
                y1 = max(0, int(round(ymin * scale)))
                x2 = min(img.shape[1], int(round(xmax * scale)))
                y2 = min(img.shape[0], int(round(ymax * scale)))
                if x2 > x1 and y2 > y1:
                    label[y1:y2, x1:x2] = cid

        _save_pair(out, stem, img, label)
        items.append((stem, int(label.max()) if label.any() else 0))

    groups = _stratified_split(items, ratios=(0.8, 0.1, 0.1), seed=seed)
    _write_split(out, groups)
    print(f"[GC10-DET] 转换完成 → {out}  共 {len(items)} 张 "
          f"(train {len(groups['train'])} / val {len(groups['val'])} / "
          f"test {len(groups['test'])})  [框级伪标签]")
    return out


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="准备 DP-SAM 实验所需的三个公开数据集")
    ap.add_argument("--dataset", default="NEU-Seg",
                    choices=sorted(DATASET_SPECS) + ["all"])
    ap.add_argument("--all", action="store_true", help="转换全部数据集")
    ap.add_argument("--long-side", type=int, default=0,
                    help="把图像最长边缩放到该尺寸（0=保持原始尺寸；GC10 建议 1024）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    targets = list(DATASET_SPECS) if args.all else [args.dataset]
    for name in targets:
        if name == "NEU-Seg":
            prepare_neu_seg(long_side=args.long_side, seed=args.seed)
        elif name == "Magnetic-Tile":
            prepare_magnetic_tile(long_side=args.long_side, seed=args.seed)
        elif name == "GC10-DET":
            # GC10 原图 2048×1000，默认压到 1024 长边以节省磁盘与 IO
            ls = args.long_side if args.long_side > 0 else 1024
            prepare_gc10(long_side=ls, seed=args.seed)

    print("\n[完成] 所有数据集已生成于 data/ 目录下，"
          "可直接用于 tools/train.py 的 --data-root 参数。")


if __name__ == "__main__":
    main()
