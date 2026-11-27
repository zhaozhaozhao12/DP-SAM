# -*- coding: utf-8 -*-
"""
小样本实验（论文 3.6 / 表 5、图 3）
=============================================================================
在 NEU-Seg 上按 1%、5%、10%、25%、50%、100% 的比例随机抽取训练样本，
其余设置不变，观察 mIoU 随标注比例的衰减曲线。

预期结论方向：从零训练网络性能快速衰减，而本文方法因保留 SAM 的通用分割先验，
衰减应显著更为平缓（论文 3.6）。

用法：
    python tools/fewshot.py --data-root /path/to/NEU-Seg \
        --sam-ckpt weights/sam_vit_b.pth --epochs 60 \
        --ratios 0.01,0.05,0.1,0.25,0.5,1.0
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from _common import (CLASS_NAMES, add_common_args, make_config,  # noqa: E402
                     make_loaders, make_model, parse_overrides)
from dpsam.engine.trainer import Trainer                         # noqa: E402
from dpsam.utils.misc import ensure_dir                          # noqa: E402


def main():
    p = argparse.ArgumentParser("DP-SAM 小样本实验")
    add_common_args(p)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--ratios", type=str, default="0.01,0.05,0.1,0.25,0.5,1.0")
    args, unknown = p.parse_known_args()

    base_overrides = parse_overrides(unknown)
    ratios = [float(x) for x in args.ratios.split(",")]
    root = ensure_dir(os.path.join(args.output, "fewshot"))
    curve = {}

    for r in ratios:
        cfg = make_config(args, dict(base_overrides))
        cfg.data.fewshot_ratio = r
        cfg.train.epochs = args.epochs
        cfg.train.batch_size = args.batch_size
        cfg.train.save_dir = os.path.join(root, f"ratio_{int(r*100):03d}")

        print("\n" + "=" * 70)
        print(f"标注比例 {r:.0%}")
        print("=" * 70)
        train_loader, val_loader = make_loaders(cfg)
        model, device = make_model(cfg)
        trainer = Trainer(model, cfg, class_names=CLASS_NAMES.get(args.dataset),
                          device=device)
        trainer.fit(train_loader, val_loader)
        curve[f"{r:.0%}"] = trainer.best_miou

    print("\n========== 表 5 不同标注比例下的 mIoU ==========")
    for k, v in curve.items():
        print(f"  {k:>5s}  mIoU {v:.2f}")

    # 图 3：mIoU 随标注比例变化曲线
    xs = [float(k.strip('%')) for k in curve]
    ys = [curve[k] for k in curve]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "o-", color="#c0392b", linewidth=2, label="DP-SAM（本文）")
    ax.set_xlabel("标注样本比例 / %")
    ax.set_ylabel("mIoU / %")
    ax.set_title("图 3  不同标注比例下 mIoU 变化曲线")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend()
    fig.tight_layout()
    png = os.path.join(root, "fig3_fewshot_curve.png")
    fig.savefig(png, dpi=200)
    plt.close(fig)

    with open(os.path.join(root, "fewshot_results.json"), "w", encoding="utf-8") as f:
        json.dump(curve, f, ensure_ascii=False, indent=2)
    print(f"[Done] 曲线已保存 {png}")


if __name__ == "__main__":
    main()
