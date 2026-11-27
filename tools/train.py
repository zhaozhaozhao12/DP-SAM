# -*- coding: utf-8 -*-
"""
训练入口
=============================================================================
Usage:
    python tools/train.py --data-root data/NEU-Seg --dataset NEU-Seg \
                          --sam-ckpt weights/sam_vit_b_01ec64.pth \
                          --image-size 256 --epochs 50 --batch-size 8 \
                          --output outputs/neu_seg_optimized

Recommended hyperparameters for 85% mIoU target:
    --lr 1e-3 --weight-decay 5e-4 --warmup-epochs 5
    --accum-steps 2 --aug-level advanced --use-ema

Output:
    <output>/config.json    Full config for reproducibility
    <output>/history.json   Per-epoch metrics, timing, memory peak
    <output>/result.json    Best metrics and parameter counts
    <output>/best.pth       Best validation checkpoint
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import (CLASS_NAMES, add_common_args, make_config,  # noqa: E402
                     make_loaders, make_model, parse_overrides)
from dpsam.engine.trainer import Trainer                          # noqa: E402
from dpsam.utils.checkpoint import save_checkpoint                # noqa: E402
from dpsam.utils.misc import (count_parameters, format_params)    # noqa: E402


def main():
    p = argparse.ArgumentParser("DP-SAM Training")
    add_common_args(p)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--accum-steps", type=int, default=1,
                   help="Gradient accumulation steps; effective batch = batch_size * accum_steps")
    p.add_argument("--fewshot", type=float, default=1.0,
                   help="Few-shot experiment: training sample ratio, e.g. 0.1")
    p.add_argument("--ablation", type=str, default="",
                   help="Ablation variant name from Table 6/7, e.g. A/B/C/D/E/F or L1~L6")
    p.add_argument("--eval-batch-size", type=int, default=0,
                   help="Validation batch size; 0 uses config default")
    p.add_argument("--aug-level", type=str, default="basic",
                   choices=["basic", "advanced"],
                   help="Data augmentation level: basic or advanced (includes defect insertion)")
    p.add_argument("--use-ema", action="store_true", default=True,
                   help="Enable EMA (Exponential Moving Average) for stable validation")
    p.add_argument("--no-ema", action="store_false", dest="use_ema",
                   help="Disable EMA")
    p.add_argument("--tta", action="store_true", default=False,
                   help="Enable Test-Time Augmentation during validation (+1-2% mIoU)")
    args, unknown = p.parse_known_args()

    overrides = parse_overrides(unknown)
    if args.ablation:
        from configs.default import ablation_variant
        overrides.update(ablation_variant(args.ablation))
        print(f"[Ablation] Applying variant {args.ablation}")

    cfg = make_config(args, overrides)
    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.train.weight_decay = args.weight_decay
    cfg.train.warmup_epochs = args.warmup_epochs
    cfg.train.accum_steps = args.accum_steps
    cfg.data.fewshot_ratio = args.fewshot
    if args.eval_batch_size:
        cfg.eval.batch_size = args.eval_batch_size
    # Advanced augmentation config
    if args.aug_level == "advanced":
        cfg.data.aug_level = "advanced"
        cfg.data.color_jitter = 0.3
        cfg.data.blur_sigma = 1.5
        cfg.data.cutout_n_holes = 3
        cfg.data.cutout_length = 0.2
        cfg.data.erode_dilate_prob = 0.3
        cfg.data.defect_insert_prob = 0.3
    # EMA config
    cfg.train.use_ema = args.use_ema
    os.makedirs(cfg.train.save_dir, exist_ok=True)

    # ---- Record full config for reproducibility ----
    with open(os.path.join(cfg.train.save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2, default=str)

    train_loader, val_loader = make_loaders(cfg, num_workers=args.num_workers)
    model, device = make_model(cfg, ckpt=args.ckpt)

    total, trainable, ratio = count_parameters(model)
    print(f"[Data] Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, "
          f"Size: {cfg.sam.image_size}")
    print(f"[Model] Total: {format_params(total)}, Trainable: {format_params(trainable)} "
          f"({ratio:.2f}%)")
    print(f"[Config] lr={cfg.train.lr}, wd={cfg.train.weight_decay}, "
          f"warmup={cfg.train.warmup_epochs}, accum={cfg.train.accum_steps}, "
          f"ema={cfg.train.use_ema}, aug={cfg.data.aug_level}")

    trainer = Trainer(model, cfg, class_names=CLASS_NAMES.get(args.dataset),
                      device=device)
    trainer.fit(train_loader, val_loader)

    # ---- Summary ----
    result = {
        "dataset": args.dataset,
        "ablation": args.ablation,
        "image_size": cfg.sam.image_size,
        "epochs": cfg.train.epochs,
        "batch_size": cfg.train.batch_size,
        "accum_steps": cfg.train.accum_steps,
        "lr": cfg.train.lr,
        "total_params": total,
        "trainable_params": trainable,
        "trainable_ratio": round(ratio, 3),
        "best_mIoU": trainer.best_miou,
        "history": trainer.history,
    }
    with open(os.path.join(cfg.train.save_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    save_checkpoint(os.path.join(cfg.train.save_dir, "last.pth"), model,
                    trainer.optimizer, None, cfg.train.epochs,
                    {"mIoU": trainer.best_miou}, cfg.to_dict())
    print(f"[Done] Results saved to {cfg.train.save_dir}, best mIoU = {trainer.best_miou:.2f}")


if __name__ == "__main__":
    main()
