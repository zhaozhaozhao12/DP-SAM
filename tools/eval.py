# -*- coding: utf-8 -*-
"""
评估入口：在测试集上输出论文表 2 / 表 3 所需的全部指标
（mIoU、mPA、Dice、BIoU、HD95 与分类别 IoU）。

用法：
    python tools/eval.py --data-root /path/to/NEU-Seg --dataset NEU-Seg \
                         --sam-ckpt weights/sam_vit_b_01ec64.pth \
                         --ckpt outputs/neu_seg/best.pth --split test --save-vis
"""

import argparse
import json
import os

from _common import (CLASS_NAMES, add_common_args, make_config,  # noqa: E402
                     make_model, parse_overrides)
from dpsam.data.datasets import build_dataset                   # noqa: E402
from dpsam.engine.evaluator import evaluate                     # noqa: E402
from dpsam.metrics.seg_metrics import format_metrics            # noqa: E402
from dpsam.utils.accel import build_loader, select_device       # noqa: E402


def main():
    p = argparse.ArgumentParser("DP-SAM 评估")
    add_common_args(p)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--batch-size", type=int, default=0,
                   help="评估批大小；0 表示取配置默认值（eval.batch_size）")
    p.add_argument("--save-vis", action="store_true", help="保存论文图 2 风格三联图")
    args, unknown = p.parse_known_args()

    cfg = make_config(args, parse_overrides(unknown))
    model, device = make_model(cfg, ckpt=args.ckpt)

    ds = build_dataset(cfg, args.split)
    bs = args.batch_size or cfg.eval.batch_size
    loader = build_loader(ds, bs, device, shuffle=False,
                          num_workers=cfg.data.num_workers)
    print(f"[Eval] {args.split} 集共 {len(ds)} 张，批大小 {bs}")

    vis_dir = os.path.join(cfg.train.save_dir, "vis")
    metrics = evaluate(model, loader, cfg, class_names=CLASS_NAMES.get(args.dataset),
                       device=device, save_vis=args.save_vis, vis_dir=vis_dir,
                       max_detail_samples=cfg.eval.max_detail_samples)

    print("\n========== 评估结果 ==========")
    print(format_metrics(metrics, CLASS_NAMES.get(args.dataset)))
    out = os.path.join(cfg.train.save_dir, f"metrics_{args.split}.json")
    os.makedirs(cfg.train.save_dir, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[Eval] 指标已写入 {out}")


if __name__ == "__main__":
    main()
