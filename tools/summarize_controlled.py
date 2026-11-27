# -*- coding: utf-8 -*-
"""
受控对照实验汇总
=============================================================================

把若干次受控实验的结果汇总成一张表，并给出相对参考实验的显著性判断。

为什么需要它
-----------------------------------------------------------------------------
X1（SoftIoU λ=1.0）与 E2 基线的 val mIoU 差了 0.30。这个数字落在
单 seed 的随机噪声量级，无法判断"真的有差异"还是"只是初始化运气"。
没有 seed 噪声尺度，一切单点比较都只是讲故事。

本脚本用同一配置的多次重复（不同 seed）估计噪声尺度 sd，
再据此判断各偏移实验的差值是否超出噪声。

统计口径
-----------------------------------------------------------------------------
· 噪声尺度：参考实验在多个 seed 上的 mIoU 样本标准差 sd（n≥2 时可用）。
· 判定：|Δ| > 2·sd 视为超出噪声（粗略的 2σ，n 小时仅作参考）；
        同时报告 |Δ|/sd 便于读者自行判断。
· n=2 时 sd 极不稳定，脚本会明确标注"样本不足，仅作参考"。

用法
-----------------------------------------------------------------------------
    python tools/summarize_controlled.py \
        --ref outputs/paper/E2_baseline/dpsam \
        --ref-seeds outputs/paper/E2_baseline/dpsam outputs/paper/E2_seed0 outputs/paper/E2_seed1 \
        --exp outputs/paper/C_softiou0.5 outputs/paper/X2_alpha0.5 \
        --out outputs/paper/summary_controlled.md
"""

import argparse
import json
import os
import statistics


def read_best(d):
    """读取一次实验的 best val mIoU 等；兼容 run_generic 与 train.py 两种 result.json。"""
    p = os.path.join(d, "result.json")
    if not os.path.isfile(p):
        return None
    j = json.load(open(p, encoding="utf-8"))
    m = j.get("best_mIoU", j.get("best_val_mIoU"))
    if m is None:
        # 退化：从 history 取最大
        h = j.get("history", [])
        vals = [r.get("mIoU") for r in h if isinstance(r.get("mIoU"), (int, float))]
        m = max(vals) if vals else None
    if m is None:
        return None
    out = {"mIoU": float(m), "epochs": j.get("epochs"),
           "train_seconds": j.get("train_seconds"),
           "seed": j.get("seed")}
    # HD95 / Dice 从 best.pth 或 history 最后一轮取
    bp = os.path.join(d, "best.pth")
    if os.path.isfile(bp):
        try:
            import torch
            ck = torch.load(bp, map_location="cpu", weights_only=False)
            mm = ck.get("metrics") or {}
            for k in ("HD95", "Dice", "mPA", "BIoU"):
                if isinstance(mm.get(k), (int, float)):
                    out[k] = float(mm[k])
            out["best_epoch"] = ck.get("epoch")
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser("受控对照实验汇总")
    ap.add_argument("--ref-seeds", nargs="*", default=[],
                    help="参考实验在多个 seed 上的目录（用于估噪声）")
    ap.add_argument("--exp", nargs="*", default=[], help="各偏移实验目录")
    ap.add_argument("--out", default="outputs/paper/summary_controlled.md")
    ap.add_argument("--criterion", type=float, default=None,
                    help="判据阈值（如 76.36）；给出后每行标注是否达成")
    a = ap.parse_args()

    ref = [read_best(d) for d in a.ref_seeds]
    ref = [r for r in ref if r]
    mi = [r["mIoU"] for r in ref]

    sd = statistics.stdev(mi) if len(mi) >= 2 else None
    mean = statistics.mean(mi) if mi else None

    lines = []
    lines.append("# 受控对照实验汇总")
    lines.append("")
    lines.append(f"生成时间：{__import__('datetime').datetime.now():%Y-%m-%d %H:%M:%S}")
    lines.append("")

    lines.append("## 1. seed 噪声尺度（参考配置重复实验）")
    lines.append("")
    lines.append("| 目录 | mIoU | HD95 | best epoch | 训练(s) |")
    lines.append("|---|---|---|---|---|")
    for d, r in zip(a.ref_seeds, ref):
        hd = r.get("HD95")
        hd_s = f"{hd:.2f}" if hd is not None else "n/a"
        ep = r.get("best_epoch", "?")
        ts = r.get("train_seconds")
        ts_s = f"{ts:.0f}" if isinstance(ts, (int, float)) else "n/a"
        lines.append(f"| `{d}` | {r['mIoU']:.4f} | {hd_s} | {ep} | {ts_s} |")
    lines.append("")
    if mean is not None:
        lines.append(f"- 均值 **{mean:.4f}**，样本数 n={len(mi)}")
        if sd is not None:
            lines.append(f"- 样本标准差 **sd = {sd:.4f}**")
            if len(mi) < 3:
                lines.append(f"- ⚠ n={len(mi)} < 3，sd 极不稳定，**仅作参考**")
        else:
            lines.append("- ⚠ 只有 1 个 seed，**无法估计噪声尺度**，任何单点比较都不可靠")
    lines.append("")

    lines.append("## 2. 各偏移实验")
    lines.append("")
    lines.append("| 实验 | mIoU | Δ vs 参考均值 | Δ/sd | HD95 | 判据 |")
    lines.append("|---|---|---|---|---|---|")
    for d in a.exp:
        r = read_best(d)
        if r is None:
            lines.append(f"| `{d}` | 未完成 | — | — | — | — |")
            continue
        delta = r["mIoU"] - mean if mean is not None else None
        ratio = (delta / sd) if (sd and delta is not None) else None
        hd = r.get("HD95")
        hd_s = f"{hd:.2f}" if hd is not None else "n/a"
        d_s = f"{delta:+.4f}" if delta is not None else "n/a"
        r_s = f"{ratio:+.2f}" if ratio is not None else "n/a"
        if a.criterion is not None:
            ok = "达成" if r["mIoU"] >= a.criterion else "未达成"
        else:
            ok = "—"
        lines.append(f"| `{d}` | {r['mIoU']:.4f} | {d_s} | {r_s} | {hd_s} | {ok} |")
    lines.append("")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[已写入] {a.out}")


if __name__ == "__main__":
    main()
