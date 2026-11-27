# -*- coding: utf-8 -*-
"""
P-2a：缺陷优先塌陷假设（H-D）
=============================================================================
前面几轮把照度脆弱性追到了「saturating clip 造成的信息丢失」，但还有一处
没有解释的不对称：

    欠曝光 δ=−0.30 掉 12.54 mIoU，过曝光 δ=+0.30 只掉 1.52 —— 相差 8 倍。
    而两侧塌陷的像素比例只差 2.5 倍（27.8% vs 11.2%）。

2.5 倍的塌陷量差解释不了 8 倍的损失差，所以塌陷的**位置**一定比数量更重要。

H-D：金属表面缺陷（划痕 / 夹杂 / 补丁）通常比背景**暗**。
     · 欠曝光时，暗的缺陷先被压到 0 → 缺陷线索被优先摧毁；
     · 过曝光时，暗的缺陷离 255 最远 → 反而保留得最久，先塌陷的是本就明亮的背景。

若 H-D 成立，照度短板就是**信息论意义上的不可逆**——不是模型不鲁棒，
而是区分缺陷所需的那部分信息被物理地抹掉了。这会把「能不能修」这个问题
从「加一个模块」改写成「只能靠训练时覆盖」。

指标（每张图、每个 δ，按 mask 分层）
-----------------------------------------------------------------------------
  collapse_defect   缺陷像素的塌陷率
  collapse_bg       背景像素的塌陷率
  ratio            二者之比（> 1 支持 H-D，欠曝光方向应显著 > 1）
  contrast_clean    干净图上 |mean(缺陷) − mean(背景)|，单位灰阶
  contrast_deg      退化后同一量
  contrast_keep     保留率（contrast_deg / contrast_clean）
  defect_std_keep   缺陷内部标准差保留率（细节线索）

Usage:
    python tools/analyze_defect_collapse.py --n 300
"""

import argparse
import csv
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from _common import make_config                               # noqa: E402
from dpsam.data.corruptions import apply_corruption           # noqa: E402
from dpsam.data.datasets import build_dataset                 # noqa: E402
from dpsam.data.preprocess import imread, imread_mask         # noqa: E402


def main():
    p = argparse.ArgumentParser("H-D 缺陷优先塌陷")
    p.add_argument("--dataset", type=str, default="NEU-Seg")
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--deltas", type=float, nargs="+",
                   default=[-0.45, -0.30, -0.15, 0.15, 0.30, 0.45])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--out-dir", type=str,
                   default="outputs/paper/P2_illum_mechanism")
    args = p.parse_args()

    cfg = make_config(argparse.Namespace(
        dataset=args.dataset, data_root=args.data_root, image_size=args.image_size,
        num_classes=0, sam_ckpt="", device="cpu", seed=42, ckpt="",
        output="outputs", num_workers=0, lite=False), {})
    ds = build_dataset(cfg, args.split)
    samples = ds.samples
    if args.n > 0 and args.n < len(samples):
        idx = np.linspace(0, len(samples) - 1, args.n).astype(int)
        samples = [samples[i] for i in idx]

    rows = []
    per_image_rows = []
    for delta in args.deltas:
        agg = {k: [] for k in ("collapse_defect", "collapse_bg",
                               "contrast_clean", "contrast_deg",
                               "contrast_keep", "defect_std_keep",
                               "defect_frac")}
        per_class = {}
        for img_p, msk_p in samples:
            name = os.path.basename(img_p)
            img = np.asarray(imread(img_p, grayscale=True), dtype=np.float32)
            deg = np.asarray(apply_corruption(img, "illumination", delta,
                                              sample_key=name), dtype=np.float32)
            msk = np.asarray(imread_mask(msk_p))
            if msk.shape != img.shape:
                continue
            defect = msk > 0
            if defect.sum() < 50:            # 缺陷太小则统计不稳
                continue

            # 塌陷 = 原图亮度不足以承受该偏移（欠曝光）/ 超过上界（过曝光）
            collapse = (img + delta <= 0) if delta < 0 else (img + delta >= 1.0)

            cd = float(collapse[defect].mean())
            cb = float(collapse[~defect].mean())
            agg["collapse_defect"].append(cd)
            agg["collapse_bg"].append(cb)
            agg["defect_frac"].append(float(defect.mean()))

            # 缺陷 vs 背景的灰度差（以灰阶为单位）
            c_clean = float(img[defect].mean() - img[~defect].mean()) * 255.0
            c_deg = float(deg[defect].mean() - deg[~defect].mean()) * 255.0
            agg["contrast_clean"].append(c_clean)
            agg["contrast_deg"].append(c_deg)
            agg["contrast_keep"].append(c_deg / c_clean if abs(c_clean) > 1e-6
                                        else float("nan"))
            s_c = float(img[defect].std()) * 255.0
            s_d = float(deg[defect].std()) * 255.0
            agg["defect_std_keep"].append(s_d / s_c if s_c > 1e-6 else float("nan"))

            # 逐缺陷类（NEU-Seg：1 夹杂 / 2 补丁 / 3 划痕）
            for c in np.unique(msk):
                c = int(c)
                if c == 0:
                    continue
                m = (msk == c)
                if m.sum() < 20:
                    continue
                per_class.setdefault(c, []).append(float(collapse[m].mean()))

            # 逐图记录：用于与 per-image mIoU 做配对相关。
            # 聚合层面的 6 个点即使单调也可能踩中巧合，逐图 n≈800 才能排除。
            per_image_rows.append({
                "name": name, "delta": delta,
                "collapse_defect": cd, "collapse_bg": cb,
                "contrast_clean": c_clean, "contrast_deg": c_deg,
                "contrast_keep": (c_deg / c_clean if abs(c_clean) > 1e-6
                                  else float("nan")),
                "defect_std_keep": (s_d / s_c if s_c > 1e-6 else float("nan")),
                "defect_frac": float(defect.mean()),
                "mean_level": float(img.mean()),
            })

        s = {k: float(np.nanmean(v)) if v else float("nan")
             for k, v in agg.items()}
        cd, cb = s["collapse_defect"], s["collapse_bg"]
        s["ratio"] = cd / cb if cb > 1e-9 else float("nan")
        s["delta"] = delta
        s["n"] = len(agg["collapse_defect"])
        s["per_class_collapse"] = {str(k): float(np.nanmean(v))
                                   for k, v in per_class.items()}
        rows.append(s)
        print(f"\n=== δ = {delta:+.2f}  (n={s['n']}) ===")
        print(f"  塌陷率  缺陷 {cd*100:5.1f}%   背景 {cb*100:5.1f}%   "
              f"比值 {s['ratio']:.2f}")
        print(f"  缺陷-背景对比度  {s['contrast_clean']:7.2f} → "
              f"{s['contrast_deg']:7.2f} 灰阶  (保留 {s['contrast_keep']*100:5.1f}%)")
        print(f"  缺陷内部细节     保留 {s['defect_std_keep']*100:5.1f}%")
        print("  逐类塌陷率: " + ", ".join(
            f"类{k}={v*100:.1f}%" for k, v in s["per_class_collapse"].items()))

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "defect_collapse.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "defect_collapse.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "defect_collapse_perimage.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        w.writeheader()
        w.writerows(per_image_rows)
    print(f"\n[Done] → {os.path.join(args.out_dir, 'defect_collapse.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
