# -*- coding: utf-8 -*-
"""
P-2b：换掉逐样本归一化的锚点，能否修复照度短板
=============================================================================
背景（P-2a 诊断，NEU-Seg test n=200）
-----------------------------------------------------------------------------
照度退化是 DP-SAM 最大的单一短板（δ=−0.30 掉 12.54 mIoU，约为信息破坏族的 5 倍）。
InputAdapter 内部有一层**逐样本 min-max 归一化**，而 min-max 的锚点恰好是
saturating clip 作用的同一个位置：欠曝光把 min 顶到 0，过曝光把 max 顶到 255。
于是归一化区间本身被退化改写，非饱和像素的相对灰度整体漂移。

换用对饱和鲁棒的锚点后，与干净图归一化结果的 MAE（相对 min-max 的倍数）：

    δ        minmax   p1p99    p5p95    meanstd   medmad
    -0.45    1.00×    0.98×    0.98×    0.27×     0.40×
    -0.30    1.00×    0.84×    0.79×    0.21×     0.36×
    -0.15    1.00×    0.58×    0.48×    0.12×     0.23×
    +0.15    1.00×    0.63×    0.39×    0.13×     0.19×
    +0.30    1.00×    0.73×    0.53×    0.19×     0.36×
    +0.45    1.00×    0.77×    0.56×    0.18×     0.38×

MAE 下降只是**必要**条件，不等于 mIoU 上升：模型是用 min-max 训练的，
InputAdapter 后的 BatchNorm 统计量也是在 min-max 输出上估计的。
换锚点会改变输入分布，clean 上完全可能掉点。因此必须由实测判定。

判据（事先定下，避免事后挑选）
-----------------------------------------------------------------------------
    ① δ=−0.30 的 test mIoU 相对现状（62.82）有提升；
    ② clean 的 test mIoU 不低于 75.36 − 1.0（允许小幅代价换大幅鲁棒性）；
    ③ 若 ① 达成但 ② 不达成，则退一步只报告「照度族平均提升 / clean 代价」，
       由读者权衡，不做单向宣传。

设计要点
-----------------------------------------------------------------------------
· 归一化方案是 InputAdapter 的一个**字符串属性**，运行时直接改即可，
  不必重建模型——5 个方案 × 7 个档位只需一次模型加载（约 20 s）。
· CLAHE 的内部二次 min-max 已统一关闭（internal_norm=False）。对 minmax
  而言那一步是恒等操作，故关闭它对原行为**完全无损**，却让「换锚点」
  成为唯一变量。这一点由 --check-invariant 显式验证。
· 为了能复用既有的配对显著性检验脚本，输出目录与文件名沿用 I 系列的布局。

Usage:
    python tools/run_p2_norm.py                       # 5 方案 × 照度全档 + clean
    python tools/run_p2_norm.py --check-invariant     # 只做无损性自检
    python tools/run_p2_norm.py --schemes minmax meanstd --deltas -0.30 -0.15
"""

import argparse
import json
import os
import platform
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from _common import (CLASS_NAMES, _cast, add_common_args,     # noqa: E402
                     make_config, make_model, parse_overrides)
from dpsam.data.corruptions import apply_corruption           # noqa: E402
from dpsam.data.datasets import build_dataset, collate_fn     # noqa: E402
from dpsam.data.preprocess import imread                      # noqa: E402
from dpsam.engine.evaluator import evaluate                   # noqa: E402
from dpsam.metrics.seg_metrics import format_metrics          # noqa: E402
from dpsam.models.input_adapter import NORM_SCHEMES           # noqa: E402
from dpsam.utils.accel import build_loader, select_device     # noqa: E402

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


# ---------------------------------------------------------------------------
# 无损性自检：确认改动没有悄悄改变 minmax 下的既有行为
# ---------------------------------------------------------------------------
def check_invariant(cfg, ckpt, device):
    """norm_scheme=minmax + CLAHE(internal_norm=False) 必须与原实现逐像素一致。

    若这条不变量不成立，历史上所有以 75.36 为基线的数据就与本次实验不可比，
    后面全部结论都要作废。所以放在最前面显式检查。
    """
    import torch.nn as nn
    from dpsam.models.clahe import CLAHE

    print("[invariant] 检查 minmax 行为是否与原实现一致")
    ok = True

    # ① CLAHE 内部开关在输入已充满 [0,1] 时应无差别（仅作结构性 sanity check）
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.random((2, 1, 64, 64)).astype(np.float32))
    x[:, 0, 0, 0] = 0.0
    x[:, 0, 0, 1] = 1.0
    a = CLAHE(clip_limit=cfg.input_adapter.clahe_clip,
              tile_grid_size=cfg.input_adapter.clahe_tile, internal_norm=True).eval()
    b = CLAHE(clip_limit=cfg.input_adapter.clahe_clip,
              tile_grid_size=cfg.input_adapter.clahe_tile, internal_norm=False).eval()
    with torch.no_grad():
        d = (a(x) - b(x)).abs().max().item()
    print(f"[invariant] CLAHE 内部归一化开关差异 = {d:.3e}  (应 ≈ 0)")
    ok &= d < 1e-6

    # ② 真实图上：整条 InputAdapter 前向，minmax 方案必须复现原实现
    from dpsam.data.corruptions import apply_pipeline  # noqa: F401
    reference = None
    model, device = make_model(cfg, device=device, ckpt=ckpt)
    model.eval()
    ds = build_dataset(cfg, "test")
    paths = [s[0] for s in ds.samples][:16]
    with torch.no_grad():
        for fp in paths:
            img = imread(fp, grayscale=True)
            t = torch.from_numpy(np.asarray(img, dtype=np.float32))[None, None].to(device)
            out_new, _ = model.input_adapter(t)
            # 原实现：min-max → CLAHE(内部再 min-max)
            lo, hi = t.amin(dim=(1, 2, 3), keepdim=True), t.amax(dim=(1, 2, 3), keepdim=True)
            g = ((t - lo) / (hi - lo + 1e-8)).clamp(0, 1)
            c1 = CLAHE(clip_limit=cfg.input_adapter.clahe_clip,
                       tile_grid_size=cfg.input_adapter.clahe_tile,
                       internal_norm=True).to(device).eval()(g, do_norm=True)
            x_old = torch.cat([g, c1, model.input_adapter.grad(g)], dim=1)
            x_old = model.input_adapter.norm(model.input_adapter.fuse(x_old))
            d2 = (out_new - x_old).abs().max().item()
            reference = d2 if reference is None else max(reference, d2)
    print(f"[invariant] 整条 adapter 与原实现最大逐元素偏差 = {reference:.3e}  (应 ≈ 0)")
    ok &= reference < 1e-5

    # ③ clean 条件下的 mIoU 必须与记录的 75.36 一致
    loader = build_loader(ds, 16, device, shuffle=False,
                          num_workers=cfg.data.num_workers, collate_fn=collate_fn)
    m = evaluate(model, loader, cfg, class_names=CLASS_NAMES.get(cfg.data.dataset),
                 device=device, save_vis=False, max_detail_samples=None,
                 per_image=False)
    miou = float(m["mIoU"])
    print(f"[invariant] clean mIoU = {miou:.4f}  (记录值 75.36，允许 ±0.05)")
    ok &= abs(miou - 75.36) < 0.05
    print("[invariant] 结果：" + ("通过" if ok else "不通过"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser("P-2b 归一化锚点对照")
    add_common_args(p)
    p.add_argument("--schemes", type=str, nargs="+", default=list(NORM_SCHEMES))
    p.add_argument("--deltas", type=float, nargs="+", default=ALL_DELTAS)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--save-dir", type=str, default="outputs/paper/P2_norm")
    p.add_argument("--per-image", action="store_true", default=True)
    p.add_argument("--check-invariant", action="store_true")
    args, unknown = p.parse_known_args()

    overrides = parse_overrides(unknown)
    run_ov = _load_run_overrides(args.ckpt) if args.ckpt else {}
    cfg = make_config(args, {**run_ov, **overrides})
    cfg.sam.image_size = args.image_size
    device = select_device(cfg.train.device)

    if args.check_invariant:
        return check_invariant(cfg, args.ckpt, device)

    model, device = make_model(cfg, device=device, ckpt=args.ckpt)
    model.eval()
    print(f"[Model] 已载入 {args.ckpt} | 可切换方案 {args.schemes}")

    ds = build_dataset(cfg, "test")
    print(f"[Data] {cfg.data.dataset}/test n={len(ds)}")

    all_rows = []
    t_start = time.time()
    for scheme in args.schemes:
        assert scheme in NORM_SCHEMES, f"未知方案 {scheme}"
        # 关键：只改这一个属性，其余权重、BN 统计量完全不动
        model.input_adapter.norm_scheme = scheme
        for delta in args.deltas:
            ds.corruption = ("illumination", delta)
            loader = build_loader(ds, args.batch_size, device, shuffle=False,
                                  num_workers=cfg.data.num_workers,
                                  collate_fn=collate_fn)
            t0 = time.time()
            metrics = evaluate(model, loader, cfg,
                               class_names=CLASS_NAMES.get(cfg.data.dataset),
                               device=device, save_vis=False,
                               max_detail_samples=None,
                               per_image=args.per_image)
            elapsed = time.time() - t0
            pi = metrics.pop("per_image", None)
            row = {
                "scheme": scheme, "corruption": "illumination", "level": delta,
                "n_samples": len(ds), "image_size": cfg.sam.image_size,
                "eval_seconds": round(elapsed, 2),
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "platform": platform.platform(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "metrics": metrics,
            }
            all_rows.append(row)
            print(f"  [{scheme:8s}] δ={delta:+.2f}  mIoU={metrics['mIoU']:.2f}  "
                  f"mPA={metrics.get('mPA', float('nan')):.2f}  "
                  f"({elapsed:.0f}s)")

            out_dir = os.path.join(args.save_dir, scheme,
                                   f"illumination_{delta}")
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"{cfg.data.dataset}_dpsam.json"),
                      "w", encoding="utf-8") as f:
                json.dump(row, f, ensure_ascii=False, indent=2)
            if pi is not None:
                with open(os.path.join(out_dir,
                                       f"{cfg.data.dataset}_dpsam_perimage.json"),
                          "w", encoding="utf-8") as f:
                    json.dump(pi, f, ensure_ascii=False)
            del loader

    # clean 单独跑一次（每个方案都要，因为归一化也作用在干净图上）
    for scheme in args.schemes:
        model.input_adapter.norm_scheme = scheme
        ds.corruption = None
        loader = build_loader(ds, args.batch_size, device, shuffle=False,
                              num_workers=cfg.data.num_workers, collate_fn=collate_fn)
        metrics = evaluate(model, loader, cfg,
                           class_names=CLASS_NAMES.get(cfg.data.dataset),
                           device=device, save_vis=False,
                           max_detail_samples=None, per_image=args.per_image)
        pi = metrics.pop("per_image", None)
        row = {"scheme": scheme, "corruption": "none", "level": 0,
               "n_samples": len(ds), "image_size": cfg.sam.image_size,
               "metrics": metrics}
        all_rows.append(row)
        print(f"  [{scheme:8s}] clean     mIoU={metrics['mIoU']:.2f}  "
              f"mPA={metrics.get('mPA', float('nan')):.2f}")
        out_dir = os.path.join(args.save_dir, scheme, "clean_0")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{cfg.data.dataset}_dpsam.json"), "w",
                  encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
        if pi is not None:
            with open(os.path.join(out_dir,
                                   f"{cfg.data.dataset}_dpsam_perimage.json"),
                      "w", encoding="utf-8") as f:
                json.dump(pi, f, ensure_ascii=False)
        del loader

    # ---- 汇总表 ----
    print("\n" + "=" * 74)
    print("scheme × δ 的 test mIoU（NEU-Seg, n=%d）" % len(ds))
    header = "scheme    " + "".join(f"{d:>9.2f}" for d in args.deltas) + f"{'clean':>9s}"
    print(header)
    for scheme in args.schemes:
        cells = []
        for d in args.deltas:
            r = next((x for x in all_rows if x["scheme"] == scheme
                      and x["corruption"] == "illumination" and abs(x["level"] - d) < 1e-9), None)
            cells.append(f"{r['metrics']['mIoU']:9.2f}" if r else f"{'-':>9s}")
        rc = next(x for x in all_rows if x["scheme"] == scheme and x["corruption"] == "none")
        cells.append(f"{rc['metrics']['mIoU']:9.2f}")
        print(f"{scheme:10s}" + "".join(cells))

    with open(os.path.join(args.save_dir, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] 总耗时 {time.time() - t_start:.0f} s → {args.save_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
