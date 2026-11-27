# -*- coding: utf-8 -*-
"""
P-2a（模型侧）：InputAdapter 三通道，谁在照度退化下拖后腿
=============================================================================
数据侧诊断（analyze_illum_channels.py）已经否掉了两个候选：

  H-C  CLAHE 在塌陷区放大噪声 → **否决**：塌陷区内 CLAHE 输出标准差恒为 0，
       那里是严格均匀的常值块，没有噪声可放大；mae_c1 与 mae_g 几乎相等，
       说明 CLAHE 只是忠实继承了塌陷，没有额外增益也没有额外损害。
  H-G  Scharr 在塌陷边界产生虚假边缘 → **部分成立且有方向性**：
         δ=−0.45  边界带梯度响应为全局均值的 11.81 倍（干净图同位置仅 2.43 倍）
         δ=−0.30  3.05 倍 vs 1.55 倍
         δ=+0.30  3.65 倍 vs 3.83 倍（无差异）
       即虚假边缘是**欠曝光特有**的，这与「欠曝光远比过曝光脆弱」
       （−12.54 vs −1.52，相差 8 倍）方向一致，值得用模型验证。

本脚本把这两个假设变成因果检验：直接关掉对应通道，看退化**损失**是否缩小。

为什么看「损失」而不是绝对 mIoU
-----------------------------------------------------------------------------
关掉任一通道都会让 clean 也掉点（模型是带着这些通道训练的），
所以绝对值不可比。可比的是**退化引起的变化量**：

    损失(δ) = mIoU(δ) − mIoU(clean)

若某通道是脆弱源，关掉它后损失应当显著缩小。

变体（全部在运行时切换属性，不重建模型、不训练）
-----------------------------------------------------------------------------
  full       三通道全开（现状）
  no_clahe   ch1 ← g     检验 H-C
  no_grad    ch2 ← g     检验 H-G
  plain      ch1, ch2 ← g（两通道同时关，作为量级参照）

Usage:
    python tools/run_p2_channel.py --ckpt outputs/paper/E2_baseline/dpsam/best.pth
"""

import argparse
import json
import os
import platform
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from _common import (CLASS_NAMES, _cast, add_common_args,     # noqa: E402
                     make_config, make_model, parse_overrides)
from dpsam.data.datasets import build_dataset, collate_fn     # noqa: E402
from dpsam.engine.evaluator import evaluate                   # noqa: E402
from dpsam.utils.accel import build_loader, select_device     # noqa: E402

# clip 值直接改 CLAHE.clip_limit：它是构造参数但只影响直方图限幅阈值，
# 运行时改即可，不必重建模型（CLAHE 无可学习权重）。
VARIANTS = {
    "full":     {"use_clahe": True,  "use_grad": True,  "clip": 2.0},
    "clahe1":   {"use_clahe": True,  "use_grad": True,  "clip": 1.0},
    "clahe05":  {"use_clahe": True,  "use_grad": True,  "clip": 0.5},
    "clahe4":   {"use_clahe": True,  "use_grad": True,  "clip": 4.0},
    "no_clahe": {"use_clahe": False, "use_grad": True,  "clip": 2.0},
    "no_grad":  {"use_clahe": True,  "use_grad": False, "clip": 2.0},
    "plain":    {"use_clahe": False, "use_grad": False, "clip": 2.0},
}
ALL_DELTAS = [-0.45, -0.30, -0.15, 0.15, 0.30, 0.45]


def _load_run_overrides(ckpt_path):
    d = os.path.dirname(os.path.abspath(ckpt_path))
    rc = os.path.join(d, "run_config.json")
    if not os.path.isfile(rc):
        return {}
    with open(rc, "r", encoding="utf-8") as f:
        cfg_json = json.load(f)
    out = {}
    for k, v in (cfg_json.get("overrides", {}) or {}).items():
        try:
            out[k] = _cast(v)
        except Exception:
            out[k] = v
    if "lora.target_modules" in out and not isinstance(out["lora.target_modules"], tuple):
        out["lora.target_modules"] = tuple(out["lora.target_modules"])
    return out


def main():
    p = argparse.ArgumentParser("P-2a 通道消融（照度）")
    add_common_args(p)
    p.add_argument("--variants", type=str, nargs="+", default=list(VARIANTS))
    p.add_argument("--deltas", type=float, nargs="+", default=ALL_DELTAS)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--save-dir", type=str, default="outputs/paper/P2_channel")
    args, unknown = p.parse_known_args()

    overrides = parse_overrides(unknown)
    run_ov = _load_run_overrides(args.ckpt) if args.ckpt else {}
    cfg = make_config(args, {**run_ov, **overrides})
    cfg.sam.image_size = args.image_size or 256
    device = select_device(cfg.train.device)

    model, device = make_model(cfg, device=device, ckpt=args.ckpt)
    model.eval()
    ds = build_dataset(cfg, "test")
    print(f"[Data] {cfg.data.dataset}/test n={len(ds)} | 变体 {args.variants}")

    rows = []
    t0 = time.time()
    for vname in args.variants:
        v = VARIANTS[vname]
        model.input_adapter.use_clahe = v["use_clahe"]
        model.input_adapter.use_grad = v["use_grad"]
        model.input_adapter.clahe.clip_limit = v.get("clip", 2.0)

        # clean 锚点：同一变体下的干净表现，用于把绝对值换算成退化损失
        ds.corruption = None
        loader = build_loader(ds, args.batch_size, device, shuffle=False,
                              num_workers=cfg.data.num_workers, collate_fn=collate_fn)
        mc = evaluate(model, loader, cfg, class_names=CLASS_NAMES.get(cfg.data.dataset),
                      device=device, save_vis=False, max_detail_samples=None,
                      per_image=True)
        clean_miou = float(mc["mIoU"])
        rows.append({"variant": vname, "corruption": "none", "level": 0,
                     "mIoU": clean_miou})
        print(f"  [{vname:9s}] clean      mIoU={clean_miou:.2f}")
        del loader

        for d in args.deltas:
            ds.corruption = ("illumination", d)
            loader = build_loader(ds, args.batch_size, device, shuffle=False,
                                  num_workers=cfg.data.num_workers, collate_fn=collate_fn)
            m = evaluate(model, loader, cfg, class_names=CLASS_NAMES.get(cfg.data.dataset),
                         device=device, save_vis=False, max_detail_samples=None,
                         per_image=True)
            miou = float(m["mIoU"])
            rows.append({"variant": vname, "corruption": "illumination", "level": d,
                         "mIoU": miou, "loss": miou - clean_miou})
            print(f"  [{vname:9s}] δ={d:+.2f}   mIoU={miou:.2f}   "
                  f"损失={miou - clean_miou:+.2f}")
            del loader

    # ---- 汇总：损失对照表 ----
    print("\n" + "=" * 78)
    print("照度退化**损失**（相对同变体 clean；越接近 0 越鲁棒）")
    print(f"{'variant':10s}" + "".join(f"{d:>9.2f}" for d in args.deltas)
          + f"{'clean':>9s}{'均值':>9s}")
    for vname in args.variants:
        cells = []
        losses = []
        for d in args.deltas:
            r = next(x for x in rows if x["variant"] == vname
                     and x["corruption"] == "illumination" and abs(x["level"] - d) < 1e-9)
            cells.append(f"{r['loss']:9.2f}")
            losses.append(r["loss"])
        rc = next(x for x in rows if x["variant"] == vname and x["corruption"] == "none")
        cells.append(f"{rc['mIoU']:9.2f}")
        cells.append(f"{sum(losses)/len(losses):9.2f}")
        print(f"{vname:10s}" + "".join(cells))

    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump({"rows": rows, "platform": platform.platform(),
                   "n_samples": len(ds),
                   "image_size": cfg.sam.image_size},
                  f, ensure_ascii=False, indent=2)
    print(f"\n[Done] 耗时 {time.time() - t0:.0f} s → {args.save_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
