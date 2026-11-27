# -*- coding: utf-8 -*-
"""
把 A1–A7 新增 run 导出到开源 results/ 镜像目录，并追加到 results/INDEX.csv。

设计要点：
  · 只复制轻量 JSON（result / history / run_config），不复制 best.pth（单文件 1.1 GB）
  · 列结构与既有 INDEX.csv 完全一致，不增删列
  · 幂等：已存在的 run 不重复追加
"""

import csv
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "outputs", "paper")

FIELDS = [
    "path", "group", "run", "model", "variant", "dataset", "epochs", "batch_size",
    "lr", "seed", "fewshot", "trainable_M", "params_M", "mIoU", "Dice", "mPA",
    "BIoU", "HD95", "minutes",
]

# (group, run 目录名, variant 标注)
RUNS = [
    ("A1_full_ft", "sam_full_bb1e-5", "full_ft_bb1e-5"),
    ("A1_full_ft", "sam_full_bb1e-4", "full_ft_bb1e-4"),
    ("A1_full_ft", "sam_full_bb1e-4_e24", "full_ft_bb1e-4"),
    ("A3_epoch_budget", "dpsam_e24", "lora"),
    ("A3_epoch_budget", "deeplabv3_r50_e24", ""),
    ("A3_epoch_budget", "lraspp_mbv3_e24", ""),
    ("A4_mt_budget", "dpsam_e24", "lora"),
    ("A4_mt_budget", "samfull_e15", "full_ft"),
    ("A4_mt_budget", "samfull_e24", "full_ft_earlystopped_superseded"),
    ("A4_mt_budget", "deeplabv3_r50_e24", ""),
    ("A4_mt_budget", "lraspp_mbv3_e15", ""),
    ("A4_mt_budget", "lraspp_mbv3_e24", ""),
    ("A5_mt_lr", "samfull_e24_bb1e-5", "full_ft_bb1e-5"),
    ("A5_mt_lr", "samfull_e24_bb3e-5", "full_ft_bb3e-5"),
    ("A5_mt_lr", "samfull_e24_noES", "full_ft_bb1e-4"),
    ("A6_gc10", "samfull_e12", "full_ft_bb1e-4"),
    ("A6_gc10", "lraspp_mbv3_e12", ""),
    ("A7_seeds", "neu_dpsam_e24_s123", "lora"),
    ("A7_seeds", "neu_samfull_e24_s123", "full_ft_bb1e-4"),
    ("A7_seeds", "neu_deeplabv3_r50_e24_s123", ""),
    ("A7_seeds", "neu_lraspp_mbv3_e24_s123", ""),
    ("A7_seeds", "mt_dpsam_e24_s123", "lora"),
    ("A7_seeds", "mt_samfull_e24_s123", "full_ft_bb1e-4"),
    ("A7_seeds", "mt_lraspp_mbv3_e24_s123", ""),
]

def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def build_row(group, run, variant):
    src = os.path.join(OUT, group, run)
    rp = os.path.join(src, "result.json")
    if not os.path.isfile(rp):
        return None
    r = load_json(rp)
    cfg = {}
    cp = os.path.join(src, "run_config.json")
    if os.path.isfile(cp):
        c = load_json(cp)
        cfg = c.get("args", c)
    t = r.get("test", {})
    return {
        "path": f"{group}/{run}/result.json",
        "group": group,
        "run": run,
        "model": cfg.get("model", r.get("model", "")),
        "variant": variant,
        "dataset": r.get("dataset", cfg.get("dataset", "")),
        "epochs": r.get("epochs", cfg.get("epochs", "")),
        "batch_size": cfg.get("batch_size", 8),
        "lr": cfg.get("lr", 0.0005),
        "seed": cfg.get("seed", r.get("seed", 42)),
        "fewshot": "",
        "trainable_M": r.get("trainable_M", ""),
        "params_M": r.get("params_M", ""),
        "mIoU": t.get("mIoU", ""),
        "Dice": t.get("Dice", ""),
        "mPA": t.get("mPA", ""),
        "BIoU": t.get("BIoU", ""),
        "HD95": t.get("HD95", ""),
        "minutes": round(r.get("train_seconds", 0) / 60.0, 1),
    }


def main():
    idx = os.path.join(RES, "INDEX.csv")
    existing = set()
    rows = []
    with open(idx, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            rows.append(row)
            existing.add(row["path"])

    added = 0
    for group, run, variant in RUNS:
        row = build_row(group, run, variant)
        if row is None:
            print(f"  [跳过] 缺 result.json：{group}/{run}")
            continue
        if row["path"] in existing:
            print(f"  [已存在] {row['path']}")
            continue
        # 复制轻量 JSON 到 results/ 镜像
        dst = os.path.join(RES, group, run)
        os.makedirs(dst, exist_ok=True)
        for fn in ("result.json", "history.json", "run_config.json"):
            s = os.path.join(OUT, group, run, fn)
            if os.path.isfile(s):
                shutil.copy2(s, os.path.join(dst, fn))
        rows.append(row)
        existing.add(row["path"])
        added += 1
        print(f"  [新增] {row['path']}")

    with open(idx, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

    print(f"\n完成：新增 {added} 条，INDEX.csv 现有 {len(rows)} 条")
    print(f"文件：{idx}")


if __name__ == "__main__":
    main()
