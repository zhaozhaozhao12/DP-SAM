# -*- coding: utf-8 -*-
"""
B0 结果分析：迁移保持率 TRR 与三条判定线
=============================================================================
输入：outputs/paper/B0_transfer/matrix.csv
输出：outputs/paper/B0_transfer/trr.csv / trr.md（可直接搬进论文的表格）

为什么用 defect-IoU 而不是二值 mIoU
-----------------------------------------------------------------------------
跨域时二值 mIoU 被背景类主导（背景占 87.6%~97.8% 像素），
NEU→MT 的二值 mIoU 只从 49.26 掉到 47.16，看上去"几乎没有迁移损失"，
但同期 defect-IoU 从 67.82 掉到 5.84 —— 差 11.6 倍。
因此**迁移损失必须以 defect-IoU 计量**，二值 mIoU 只作参考。

TRR 定义
-----------------------------------------------------------------------------
    TRR(S → T, m) = defectIoU_m(S → T) / defectIoU_m(T → T)

即"换到未见产线后还剩下多少缺陷判别能力"。
"""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "outputs", "paper", "B0_transfer")
SRC_CSV = os.path.join(OUT, "matrix.csv")

DATASETS = ["NEU-Seg", "Magnetic-Tile", "GC10-DET"]
MODELS = ["dpsam_lora", "sam_full", "deeplabv3_r50", "lraspp_mbv3"]
PRETTY = {"dpsam_lora": "DP-SAM (LoRA)", "sam_full": "SAM-Full",
          "deeplabv3_r50": "DeepLabV3-R50", "lraspp_mbv3": "LR-ASPP-MBV3"}


def load():
    rows = []
    with open(SRC_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if "selfcheck" in r["target"]:
                continue
            rows.append(r)
    return rows


def index(rows):
    d = {}
    for r in rows:
        key = r["key"].split("_", 1)
        # key 形如 neu_dpsam_lora → src 前缀 neu / model 名 dpsam_lora
        short = {"NEU-Seg": "neu", "Magnetic-Tile": "mt", "GC10-DET": "gc"}
        for full, pre in short.items():
            if r["key"].startswith(pre + "_") and r["source"] == full:
                model = r["key"][len(pre) + 1:]
                d[(full, model, r["target"])] = r
    return d


def f(x, nd=2):
    return f"{float(x):.{nd}f}"


def main():
    rows = load()
    idx = index(rows)
    lines = []
    w = lines.append

    w("# B0 跨域冷启动迁移矩阵（零样本）\n")
    w("评测口径：所有缺陷类合并为 1 类（二值崩塌）。"
      "**迁移损失以 defect-IoU 计量**——二值 mIoU 被背景主导，不敏感。\n")
    w("TRR(S→T) = defectIoU(S→T) / defectIoU(T→T)，即迁移保持率。\n")

    # ---- 表 1：defect-IoU 矩阵 ----
    w("\n## 表 1： defect-IoU（缺陷类 IoU，%），行=源域，列=目标域\n")
    w("| 源域 \\ 目标域 | " + " | ".join(
        f"{t}<br>DP-SAM | {t}<br>SAM-Full | {t}<br>DeepLabV3 | {t}<br>LR-ASPP"
        for t in DATASETS) + " |")
    w("|---|" + "---:|" * 12)
    for s in DATASETS:
        cells = []
        for t in DATASETS:
            for m in MODELS:
                r = idx.get((s, m, t))
                cells.append(f(r["defect_IoU"]) if r else "—")
        w(f"| **{s}** | " + " | ".join(cells) + " |")

    # ---- 表 2：TRR ----
    w("\n## 表 2：迁移保持率 TRR = defectIoU(S→T) / defectIoU(T→T)\n")
    w("| 方向 | DP-SAM | SAM-Full | DeepLabV3-R50 | LR-ASPP-MBV3 | SAM系均值 | CNN系均值 | SAM/CNN |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    trr_rows = []
    for s in DATASETS:
        for t in DATASETS:
            if s == t:
                continue
            vals = {}
            for m in MODELS:
                r = idx.get((s, m, t))
                o = idx.get((t, m, t))
                if r and o and float(o["defect_IoU"]) > 0:
                    vals[m] = float(r["defect_IoU"]) / float(o["defect_IoU"])
            if len(vals) < 4:
                continue
            sam = (vals["dpsam_lora"] + vals["sam_full"]) / 2
            cnn = (vals["deeplabv3_r50"] + vals["lraspp_mbv3"]) / 2
            ratio = sam / cnn if cnn > 0 else float("nan")
            trr_rows.append((s, t, vals, sam, cnn, ratio))
            w(f"| {s} → {t} | " + " | ".join(f(vals[m], 3) for m in MODELS) +
              f" | **{f(sam,3)}** | {f(cnn,3)} | **{f(ratio,2)}×** |")

    # ---- 三条判定线 ----
    n_dir = len(trr_rows)
    sam_wins = sum(1 for r in trr_rows if r[5] > 1.0)
    peft_wins = sum(1 for r in trr_rows if r[2]["dpsam_lora"] > r[2]["sam_full"])
    w(f"\n## 三条判定线\n")
    w(f"1. **SAM 系是否比 CNN 系更抗迁移？** "
      f"{sam_wins}/{n_dir} 个方向上 SAM 系均值 TRR 更高"
      f"（{'是' if sam_wins == n_dir else '不完全'}）。")
    w(f"2. **PEFT 是否比全参微调更抗迁移？** "
      f"{peft_wins}/{n_dir} 个方向上 DP-SAM(LoRA) 的 TRR 高于 SAM-Full"
      f"（{'是' if peft_wins == n_dir else '不完全'}）。")
    w(f"3. **同域精度排序是否在跨域后保留？** 见下表。\n")

    # ---- 表 3：排序翻转 ----
    w("\n## 表 3：同域排序 vs 跨域后的绝对精度排序\n")
    w("| 目标域 | 同域排序（defect-IoU） | 跨域最优来源 |")
    w("|---|---|---|")
    for t in DATASETS:
        order = sorted(MODELS, key=lambda m: -float(idx[(t, m, t)]["defect_IoU"]))
        best = None
        for s in DATASETS:
            if s == t:
                continue
            for m in MODELS:
                r = idx.get((s, m, t))
                if r and (best is None or float(r["defect_IoU"]) > best[1]):
                    best = (f"{s}/{PRETTY[m]}", float(r["defect_IoU"]))
        w(f"| {t} | " + " > ".join(PRETTY[m].split(" (")[0] for m in order) +
          f" | {best[0]}（{f(best[1])}） |")

    with open(os.path.join(OUT, "trr.md"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[OK] 已写出 {os.path.join(OUT, 'trr.md')}")


if __name__ == "__main__":
    main()
