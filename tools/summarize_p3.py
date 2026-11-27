# -*- coding: utf-8 -*-
"""
P-3 结果汇总：三个臂 vs 两条参照线
=============================================================================
参照线（均来自既有实验，非本脚本产生）：
    · 75.36  E2_baseline 的 DP-SAM 原始 test mIoU
    · 77.03  在其上前置固定 unsharp a=1（免训练，一行预处理）

判据：可学习版本只有在 test mIoU 超过 77.03 时才值得引入模块；
      否则如实报告为负面结果。

Usage:
    python tools/summarize_p3.py --dir outputs/paper/P3_hfb
"""

import argparse
import csv
import glob
import json
import os

BASELINE_MIOU = 75.36      # E2_baseline/dpsam，test split
FIXED_UNSHARP = 77.03      # 同一检查点 + 固定 unsharp a=1（免训练）

ARM_LABEL = {"placebo": "安慰剂(只续训 InputAdapter)",
             "hfb0": "HFB 门控初值0(起点=原模型)",
             "hfb1": "HFB 门控初值1(起点=固定unsharp)"}


def load(dirpath):
    rows = []
    for p in sorted(glob.glob(os.path.join(dirpath, "*", "result.json"))):
        d = json.load(open(p, encoding="utf-8"))
        arm = os.path.basename(os.path.dirname(p))
        tm = d.get("test_metrics", {}) or {}
        rows.append({
            "arm": arm,
            "label": ARM_LABEL.get(arm, arm),
            "seed": d.get("seed"),
            "epochs": d.get("epochs"),
            "trainable": d.get("trainable_params"),
            "best_val": d.get("best_val_mIoU"),
            "test_mIoU": tm.get("mIoU"),
            "test_mPA": tm.get("mPA"),
            "test_Dice": tm.get("Dice"),
            "test_BIoU": tm.get("BIoU"),
            "test_HD95": tm.get("HD95"),
            "vs_baseline": (round(tm["mIoU"] - BASELINE_MIOU, 2)
                            if tm.get("mIoU") is not None else None),
            "vs_fixed_unsharp": (round(tm["mIoU"] - FIXED_UNSHARP, 2)
                                 if tm.get("mIoU") is not None else None),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/paper/P3_hfb")
    ap.add_argument("--out", default="outputs/paper/P3_hfb/P3_summary.csv")
    args = ap.parse_args()

    rows = load(args.dir)
    if not rows:
        print("未找到任何 result.json")
        return 1

    print(f"参照线：E2_baseline={BASELINE_MIOU}  固定 unsharp={FIXED_UNSHARP}")
    print()
    hdr = (f"{'臂':28s} {'seed':>5s} {'可训练':>7s} {'best_val':>9s} "
           f"{'test':>7s} {'vs基线':>8s} {'vs固定锐化':>11s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        v = f"{r['best_val']:.2f}" if r["best_val"] is not None else "-"
        t = f"{r['test_mIoU']:.2f}" if r["test_mIoU"] is not None else "-"
        a = f"{r['vs_baseline']:+.2f}" if r["vs_baseline"] is not None else "-"
        b = (f"{r['vs_fixed_unsharp']:+.2f}"
             if r["vs_fixed_unsharp"] is not None else "-")
        print(f"{r['label']:28s} {str(r['seed']):>5s} {r['trainable']:>7d} "
              f"{v:>9s} {t:>7s} {a:>8s} {b:>11s}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n→ {args.out}")

    # ---- 结论判定 ----
    hfb = [r for r in rows if r["arm"].startswith("hfb")
           and r["test_mIoU"] is not None]
    if not hfb:
        print("\n尚无可判定的 HFB 结果")
        return 0
    best = max(hfb, key=lambda r: r["test_mIoU"])
    print(f"\n最优 HFB 臂：{best['label']}  test mIoU = {best['test_mIoU']:.2f}")
    if best["test_mIoU"] > FIXED_UNSHARP:
        print(f"  ✓ 超过固定 unsharp {best['test_mIoU'] - FIXED_UNSHARP:+.2f}"
              f" → 可学习高频支路成立")
    else:
        print(f"  ✗ 未超过固定 unsharp {best['test_mIoU'] - FIXED_UNSHARP:+.2f}"
              f" → 应写成负面结果：固定预处理已足够")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
