# -*- coding: utf-8 -*-
"""
P-2a：H-D 的逐图因果检验
=============================================================================
聚合层面的证据（6 个 δ 档）显示，缺陷塌陷率与 mIoU 损失几乎完美单调对应。
但 6 个点即使完全单调，也可能是踩中排列——恰好同序的概率 1/720 ≈ 0.0014，
不算荒谬，且聚合掩盖了图与图之间的差异。

因此这里做**逐图**配对相关：把同一张图在同一 δ 下的
「缺陷塌陷率 / 背景塌陷率 / 对比度保留率」与其 mIoU 损失配对，
在 n≈5000 的量级上检验 H-D。

同时报告按 δ 分组的结果与偏相关（控制缺陷占比这一混淆：
大缺陷本来就好分割，若不做控制，塌陷率可能只是 defect_frac 的代理）。

Usage:
    python tools/analyze_p2_corr.py
"""

import argparse
import csv
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402
from scipy import stats                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


def load_pred(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "name": r["name"], "delta": float(r["delta"]),
                "collapse_defect": float(r["collapse_defect"]),
                "collapse_bg": float(r["collapse_bg"]),
                "contrast_keep": float(r["contrast_keep"]),
                "defect_std_keep": float(r["defect_std_keep"]),
                "defect_frac": float(r["defect_frac"]),
                "mean_level": float(r["mean_level"]),
            })
    return rows


def load_miou(base, delta, dataset="NEU-Seg"):
    tag = "clean_0" if abs(delta) < 1e-9 else f"illumination_{delta:g}"
    p = os.path.join(base, tag, f"{dataset}_dpsam_perimage.json")
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    return {x["name"]: float(x["mIoU"]) for x in d}


def corr_report(x, y, label, n_min=30):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < n_min:
        return {"label": label, "n": len(x), "note": "样本不足"}
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    return {"label": label, "n": len(x), "pearson_r": float(pr),
            "pearson_p": float(pp), "spearman_r": float(sr),
            "spearman_p": float(sp)}


def partial_corr(x, y, z):
    """控制 z 后 x 与 y 的 Pearson 偏相关。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 30:
        return float("nan")
    Z = np.column_stack([np.ones_like(z), z])
    bx = np.linalg.lstsq(Z, x, rcond=None)[0]
    by = np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(x - Z @ bx, y - Z @ by)[0, 1])


def main():
    p = argparse.ArgumentParser("H-D 逐图相关检验")
    p.add_argument("--pred-csv", type=str,
                   default="outputs/paper/P2_illum_mechanism/"
                           "defect_collapse_perimage.csv")
    p.add_argument("--miou-base", type=str,
                   default="outputs/paper/P2_norm/minmax")
    p.add_argument("--dataset", type=str, default="NEU-Seg")
    p.add_argument("--out", type=str,
                   default="outputs/paper/P2_illum_mechanism/p2_corr.json")
    args = p.parse_args()

    preds = load_pred(args.pred_csv)
    deltas = sorted(set(r["delta"] for r in preds))
    clean = load_miou(args.miou_base, 0.0, args.dataset)

    # ---- 配对：逐图的 mIoU 损失 ----
    pairs = {d: [] for d in deltas}
    for r in preds:
        d = r["delta"]
        md = load_miou_cache = None
        pairs[d].append(r)
    # 逐档一次性载入，避免重复 IO
    mious = {d: load_miou(args.miou_base, d, args.dataset) for d in deltas}

    records = []
    for d in deltas:
        for r in pairs[d]:
            nm = r["name"]
            if nm not in clean or nm not in mious[d]:
                continue
            records.append({**r, "miou_clean": clean[nm],
                            "miou_deg": mious[d][nm],
                            "loss": mious[d][nm] - clean[nm]})

    print(f"[Data] 配对样本 {len(records)} 条  "
          f"(δ 档位 {deltas})")

    feats = ["collapse_defect", "collapse_bg", "contrast_keep",
             "defect_std_keep", "defect_frac"]

    out = {"n_pairs": len(records), "overall": [], "by_delta": {},
           "partial": {}}

    # ---- 全样本 ----
    print("\n=== 全样本（跨 δ 合并）===")
    for f in feats:
        rep = corr_report([r[f] for r in records], [r["loss"] for r in records], f)
        out["overall"].append(rep)
        print(f"  {f:18s} Pearson r={rep['pearson_r']:+.3f} "
              f"(p={rep['pearson_p']:.2e})  Spearman ρ={rep['spearman_r']:+.3f} "
              f"(p={rep['spearman_p']:.2e})  n={rep['n']}")

    # ---- 按 δ 分组：档位内的图间差异是否也遵循同一规律 ----
    print("\n=== 按 δ 分组（档位内逐图）===")
    for d in deltas:
        rs = [r for r in records if abs(r["delta"] - d) < 1e-9]
        row = {}
        for f in feats:
            rep = corr_report([r[f] for r in rs], [r["loss"] for r in rs], f)
            row[f] = rep
        out["by_delta"][str(d)] = row
        cd = row["collapse_defect"]
        cb = row["collapse_bg"]
        print(f"  δ={d:+.2f} n={len(rs):4d} | 缺陷塌陷 ρ={cd['spearman_r']:+.3f} "
              f"(p={cd['spearman_p']:.1e}) | 背景塌陷 ρ={cb['spearman_r']:+.3f} "
              f"(p={cb['spearman_p']:.1e})")

    # ---- 偏相关：控制缺陷占比 ----
    print("\n=== 偏相关（控制 defect_frac）===")
    for f in feats:
        if f == "defect_frac":
            continue
        pc = partial_corr([r[f] for r in records], [r["loss"] for r in records],
                          [r["defect_frac"] for r in records])
        out["partial"][f] = pc
        print(f"  {f:18s} 偏相关 r={pc:+.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
