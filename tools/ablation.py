# -*- coding: utf-8 -*-
"""
消融实验批处理（论文表 6、表 7）
=============================================================================
表 6：以“冻结 SAM 编码器 + 原生掩膜解码器 + 网格点提示”为基线（A），
      逐步叠加输入自适应层、LoRA 适配、DPG 提示、MSG 解码器、边界损失（B~F）。
表 7：LoRA 插入位置（仅 W_q / 仅 W_v / W_q+W_v / 四个矩阵）
      与秩配置（均匀 r=16、均匀 r=8、深度递减 16→4）。

用法：
    python tools/ablation.py --data-root /path/to/NEU-Seg \
        --sam-ckpt weights/sam_vit_b.pth --table 6 --epochs 50
    python tools/ablation.py --data-root /path/to/NEU-Seg \
        --sam-ckpt weights/sam_vit_b.pth --table 7 --epochs 50
"""

import argparse
import json
import os

from _common import (CLASS_NAMES, add_common_args, make_config,  # noqa: E402
                     make_loaders, make_model, parse_overrides)
from dpsam.engine.trainer import Trainer                         # noqa: E402
from dpsam.utils.misc import ensure_dir                          # noqa: E402

VARIANTS = {
    6: ["A", "B", "C", "D", "E", "F"],
    7: ["L1", "L2", "L3", "L4", "L5", "L6"],
}
DESC = {
    "A": "基线：冻结编码器 + 原生解码器 + 网格点提示",
    "B": "+ 输入自适应层（式 1）",
    "C": "+ LoRA 适配（式 2、3）",
    "D": "+ DPG 自动提示（式 4、5、6）",
    "E": "+ MSG-Decoder（式 7、8、9）",
    "F": "+ 边界损失（式 12）完整模型",
    "L1": "仅适配 W_q，r=16 均匀",
    "L2": "仅适配 W_v，r=16 均匀",
    "L3": "适配 W_q 与 W_v，r=16 均匀",
    "L4": "适配 W_q/k/v/o 四个矩阵，r=16 均匀",
    "L5": "适配 W_q 与 W_v，r=8 均匀",
    "L6": "本文：适配 W_q 与 W_v，深度递减 16→4",
}


def main():
    from configs.default import ablation_variant

    p = argparse.ArgumentParser("DP-SAM 消融实验")
    add_common_args(p)
    p.add_argument("--table", type=int, default=6, choices=[6, 7])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--variants", type=str, default="", help="逗号分隔，默认跑整张表")
    args, unknown = p.parse_known_args()

    base_overrides = parse_overrides(unknown)
    variants = args.variants.split(",") if args.variants else VARIANTS[args.table]

    results = {}
    root = ensure_dir(os.path.join(args.output, f"ablation_table{args.table}"))

    for name in variants:
        name = name.strip()
        if not name:
            continue
        ov = dict(base_overrides)
        ov.update(ablation_variant(name))
        cfg = make_config(args, ov)
        cfg.train.epochs = args.epochs
        cfg.train.batch_size = args.batch_size
        cfg.train.save_dir = os.path.join(root, name)

        print("\n" + "=" * 70)
        print(f"消融方案 {name}：{DESC.get(name, '')}")
        print(f"覆盖配置：{ablation_variant(name)}")
        print("=" * 70)

        train_loader, val_loader = make_loaders(cfg)
        model, device = make_model(cfg)
        trainer = Trainer(model, cfg, class_names=CLASS_NAMES.get(args.dataset),
                          device=device)
        trainer.fit(train_loader, val_loader)
        results[name] = {
            "desc": DESC.get(name, ""),
            "best_mIoU": trainer.best_miou,
            "history": trainer.history,
        }

    print("\n\n========== 消融汇总 ==========")
    for name, r in results.items():
        print(f"  {name:<4s} mIoU {r['best_mIoU']:6.2f}   {r['desc']}")

    out = os.path.join(root, "ablation_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({k: {"desc": v["desc"], "best_mIoU": v["best_mIoU"]}
                   for k, v in results.items()}, f, ensure_ascii=False, indent=2)
    print(f"[Done] 汇总已写入 {out}")


if __name__ == "__main__":
    main()
