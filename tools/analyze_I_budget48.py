# -*- coding: utf-8 -*-
"""
I / budget-48 结果分析
=============================================================================

回答稿件局限性第 9 条：24 epoch 的 1.36 mIoU 残差，是"预算不足"还是"真的残差"？

    python tools/analyze_I_budget48.py

输出
-----------------------------------------------------------------------------
  1. 两个模型在 24 / 48 epoch 下的 test 指标与残差变化
  2. val 曲线：best epoch 是否随预算后移、后 12 轮是否还在涨
  3. 早停反事实：若保留 patience=10，各自会在第几轮被截断
  4. 与已测得的 seed 噪声地板（NEU-Seg sd = 0.498）比较，判断变化是否超出噪声
"""

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "outputs", "paper", "I_budget48")

# 参考实验（24 epoch）
REF = {
    "SAM-Full": os.path.join(ROOT, "outputs", "paper", "A1_full_ft", "sam_full_bb1e-4_e24"),
    "LR-ASPP-MobileNetV3": os.path.join(ROOT, "outputs", "paper", "A3_epoch_budget", "lraspp_mbv3_e24"),
}
# 本次（48 epoch）
NEW = {
    "SAM-Full": os.path.join(OUT, "samfull_e48"),
    "LR-ASPP-MobileNetV3": os.path.join(OUT, "lraspp_e48"),
}

# NEU-Seg test 的三种子噪声地板（阶段 6 实测）
NOISE_SD_NEU = 0.498


def load(d):
    p = os.path.join(d, "result.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def val_curve(r):
    return [h.get("mIoU") for h in (r.get("history") or [])]


def es_truncation_epoch(curve, patience=10):
    """若保留 patience=10，训练会在第几轮被截断（1-based）。返回 None 表示不会截断。"""
    best, no_improve = -1.0, 0
    for i, v in enumerate(curve, start=1):
        if v > best:
            best, no_improve = v, 0
        else:
            no_improve += 1
        if no_improve >= patience:
            return i
    return None


def last_gain(curve, k=12):
    """最后 k 轮相对其起点的增量，衡量"是否还在涨"。"""
    if len(curve) <= k:
        return None
    return curve[-1] - curve[-k - 1]


def main():
    data = {}
    for name in REF:
        r24, r48 = load(REF[name]), load(NEW[name])
        if r48 is None:
            print(f"[!] {name}: 48 epoch 结果尚未生成（{NEW[name]}）")
        data[name] = (r24, r48)

    if any(v[1] is None for v in data.values()):
        print("\n部分实验未完成，先打印已完成的对比。\n")

    print("=" * 88)
    print("I / budget-48：NEU-Seg 训练预算 24 → 48 epoch（seed 42，其余全部受控复原）")
    print("=" * 88)

    rows = []
    for name, (r24, r48) in data.items():
        t24 = (r24 or {}).get("test") or {}
        t48 = (r48 or {}).get("test") or {}
        rows.append({
            "model": name,
            "mIoU24": t24.get("mIoU"), "mIoU48": t48.get("mIoU"),
            "HD95_24": t24.get("HD95"), "HD95_48": t48.get("HD95"),
            "train_h24": (r24 or {}).get("train_seconds", 0) / 3600,
            "train_h48": (r48 or {}).get("train_seconds", 0) / 3600,
        })

    print("\n[1] test 指标（无 TTA，与参考实验口径一致）")
    print(f"    {'模型':<24}{'mIoU@24':>10}{'mIoU@48':>10}{'Δ':>9}{'HD95@24':>10}{'HD95@48':>10}")
    print("    " + "-" * 72)
    for r in rows:
        d = (r["mIoU48"] - r["mIoU24"]) if (r["mIoU24"] is not None and r["mIoU48"] is not None) else None
        ds = f"{d:+.3f}" if d is not None else "  n/a"
        h24 = f"{r['HD95_24']:.2f}" if r["HD95_24"] is not None else "n/a"
        h48 = f"{r['HD95_48']:.2f}" if r["HD95_48"] is not None else "n/a"
        print(f"    {r['model']:<24}{r['mIoU24']:>10.3f}"
              f"{(r['mIoU48'] if r['mIoU48'] is not None else float('nan')):>10.3f}"
              f"{ds:>9}{h24:>10}{h48:>10}")

    a, b = rows[0], rows[1]
    if None not in (a["mIoU24"], a["mIoU48"], b["mIoU24"], b["mIoU48"]):
        res24 = b["mIoU24"] - a["mIoU24"]
        res48 = b["mIoU48"] - a["mIoU48"]
        print(f"\n[2] 残差（LR-ASPP − SAM-Full）")
        print(f"    @24 epoch : {res24:+.3f} mIoU")
        print(f"    @48 epoch : {res48:+.3f} mIoU")
        print(f"    变化      : {res48 - res24:+.3f} mIoU  "
              f"（NEU-Seg 种子噪声 sd = {NOISE_SD_NEU}，Δ 的噪声约 "
              f"{NOISE_SD_NEU * 2 ** 0.5:.2f}）")
        print(f"    残差缩小比例: {(res24 - res48) / res24 * 100:.1f}%")

    print("\n[3] val 曲线形态")
    for name, (r24, r48) in data.items():
        for tag, r in (("24ep", r24), ("48ep", r48)):
            if not r:
                continue
            c = val_curve(r)
            best_ep = max(range(len(c)), key=lambda i: c[i]) + 1
            g = last_gain(c, 12)
            print(f"    {name:<24}{tag}: best@ep{best_ep:<3} "
                  f"val={max(c):.3f}  末12轮增量={g:+.3f}  "
                  f"末轮={c[-1]:.3f}  实际训练轮数={len(c)}")

    print("\n[4] 早停反事实：若保留 patience=10 会在第几轮截断")
    for name, (r24, r48) in data.items():
        for tag, r in (("24ep", r24), ("48ep", r48)):
            if not r:
                continue
            tr = es_truncation_epoch(val_curve(r), 10)
            print(f"    {name:<24}{tag}: "
                  f"{('第 %d 轮截断' % tr) if tr else '不截断（跑满）'}")

    print("\n[5] 训练耗时")
    for r in rows:
        print(f"    {r['model']:<24} 24ep {r['train_h24']:.2f} h   "
              f"48ep {r['train_h48']:.2f} h")

    print("\n" + "=" * 88)
    print("判据（写进稿件的口径）")
    print("=" * 88)
    print("  · 若 48 epoch 下残差相对 24 epoch 缩小 < 1.0 mIoU（≈2×种子噪声），")
    print("    则 1.36 mIoU 可表述为『在 24–48 epoch 预算区间内稳定』，")
    print("    局限条款从『可能继续缩小』降级为『已实测不随预算缩小』。")
    print("  · 若缩小 ≥ 1.0 mIoU，则 1.36 必须明确改写为预算的函数，")
    print("    并给出 48 epoch 下的新数值。")
    print("  · 单 seed（42）结论，不替代多种子；方向上仍需注明。")


if __name__ == "__main__":
    sys.exit(main())
