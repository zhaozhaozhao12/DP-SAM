# -*- coding: utf-8 -*-
"""命令行工具共享的辅助函数：路径引导、配置构造、数据加载器与模型构建。"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.default import build_config                          # noqa: E402
from dpsam.data.datasets import build_dataset, collate_fn         # noqa: E402
from dpsam.models.dp_sam import build_dp_sam                      # noqa: E402
from dpsam.utils.accel import (build_loader, select_device,       # noqa: E402
                               setup_acceleration, to_channels_last)
from dpsam.utils.misc import set_seed                             # noqa: E402

# 各数据集的默认类别名（用于分类别 IoU 输出）
# 顺序必须与 tools/prepare_datasets.py 中的类别索引一致
CLASS_NAMES = {
    "NEU-Seg": ["背景", "夹杂", "补丁", "划痕"],
    "NEUSeg": ["背景", "夹杂", "补丁", "划痕"],
    "Magnetic-Tile": ["背景", "气孔", "断裂", "裂纹", "磨损", "研磨不均"],
    "MagneticTile": ["背景", "气孔", "断裂", "裂纹", "磨损", "研磨不均"],
    "GC10-DET": ["背景", "折痕", "月牙弯", "夹杂物", "油斑", "冲孔",
                 "轧痕", "丝斑", "腰折", "水斑", "焊接线"],
    "GC10DET": ["背景", "折痕", "月牙弯", "夹杂物", "油斑", "冲孔",
                "轧痕", "丝斑", "腰折", "水斑", "焊接线"],
}

# 数据集 → 默认参数（图像分辨率按显存与收敛速度权衡，见实验报告）
DATASET_DEFAULTS = {
    "NEU-Seg": {"num_classes": 4, "image_size": 512},
    "NEUSeg": {"num_classes": 4, "image_size": 512},
    "Magnetic-Tile": {"num_classes": 6, "image_size": 512},
    "MagneticTile": {"num_classes": 6, "image_size": 512},
    # GC10 原图 2048×1000，长宽比悬殊，缩到 1024 兼顾细节与显存
    "GC10-DET": {"num_classes": 11, "image_size": 1024},
    "GC10DET": {"num_classes": 11, "image_size": 1024},
}


def parse_overrides(unknown: list) -> dict:
    """把 --lora.r_max=8 这类参数解析成 {'lora.r_max': 8}。"""
    out = {}
    i = 0
    while i < len(unknown):
        tok = unknown[i]
        if tok.startswith("--") and "." in tok:
            key = tok[2:]
            if "=" in key:
                k, v = key.split("=", 1)
                out[k] = _cast(v)
            else:
                i += 1
                out[key] = _cast(unknown[i]) if i < len(unknown) else True
        i += 1
    return out


def _cast(v):
    if isinstance(v, bool):
        return v
    low = str(v).lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("none", "null"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    if str(v).startswith("(") or str(v).startswith("["):
        return eval(v)          # 仅限元组/列表形式的本地输入
    return v


def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--data-root", type=str, default="", help="数据集根目录")
    p.add_argument("--dataset", type=str, default="NEU-Seg", help="数据集名称")
    p.add_argument("--sam-ckpt", type=str, default="", help="官方 SAM 权重路径")
    p.add_argument("--image-size", type=int, default=0,
                   help="输入分辨率；0 表示按数据集取默认值")
    p.add_argument("--num-classes", type=int, default=0, help="类别数（含背景）")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", type=str, default="", help="DP-SAM 检查点（续训/评估）")
    p.add_argument("--output", type=str, default="outputs", help="输出目录")
    p.add_argument("--num-workers", type=int, default=None,
                   help="数据加载进程数；默认 min(8, CPU 核心数)")
    p.add_argument("--lite", action="store_true",
                   help="轻量预设：收窄解码器，把可训练参数压到论文 2.7 宣称的约 2% 量级")
    return p


def make_config(args, overrides: dict):
    """根据命令行参数构造配置；未显式指定的数据集相关项自动取默认值。"""
    if args.lite:
        from configs.default import lite_variant
        overrides = {**lite_variant(), **overrides}
    cfg = build_config(**overrides)

    defaults = DATASET_DEFAULTS.get(args.dataset, {})
    cfg.data.dataset = args.dataset
    cfg.data.root = args.data_root or os.path.join("data", args.dataset)
    cfg.sam.checkpoint = args.sam_ckpt
    cfg.sam.image_size = args.image_size or defaults.get("image_size", 512)
    cfg.data.num_classes = args.num_classes or defaults.get("num_classes", 4)
    cfg.data.seed = args.seed
    cfg.train.seed = args.seed
    cfg.train.save_dir = args.output
    cfg.train.device = args.device
    return cfg


def make_loaders(cfg, batch_size=None, num_workers=None, val_batch_size=None):
    """
    构造训练/验证 DataLoader。

    验证阶段使用与训练相同的批大小（默认是 1），因为评估以 no_grad 运行、
    显存占用远低于训练，大批次可显著缩短每轮验证耗时。
    """
    device = select_device(cfg.train.device)
    setup_acceleration(device, verbose=False)

    train_ds = build_dataset(cfg, "train")
    val_ds = build_dataset(cfg, "val")

    bs = batch_size or cfg.train.batch_size
    vbs = val_batch_size or cfg.eval.batch_size
    nw = num_workers if num_workers is not None else cfg.data.num_workers

    train_loader = build_loader(train_ds, bs, device, shuffle=True, num_workers=nw,
                                collate_fn=collate_fn, drop_last=True)
    val_loader = build_loader(val_ds, vbs, device, shuffle=False, num_workers=nw,
                              collate_fn=collate_fn)
    return train_loader, val_loader


def make_model(cfg, device=None, ckpt=None):
    """构建模型并载入 SAM 预训练权重（可选继续载入 DP-SAM 检查点）。"""
    set_seed(cfg.train.seed)
    device = device or select_device(cfg.train.device)
    model = build_dp_sam(cfg, num_classes=cfg.data.num_classes)
    if ckpt and os.path.isfile(ckpt):
        from dpsam.utils.checkpoint import load_checkpoint
        info = load_checkpoint(ckpt, model, map_location="cpu", strict=False)
        print(f"[CKPT] 载入 {ckpt}（epoch {info['epoch']}, mIoU "
              f"{info['metrics'].get('mIoU', '?')}）")
    model.to(device)
    to_channels_last(model, device)
    return model, device
