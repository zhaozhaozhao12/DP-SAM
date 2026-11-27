# -*- coding: utf-8 -*-
"""X4 免训练 unsharp 复现实验的汇总与显著性分析。

读 outputs/paper/X4_unsharp/<tag>/{clean_0.0,unsharp_<a>}/*.json，
按图像名配对，输出：

  1) 逐检查点：clean 与各 a 档的 mIoU / HD95，以及相对 clean 的配对检验
     （paired t、Wilcoxon、Cohen's d、bootstrap 95% CI）——n = 测试集规模，
     灵敏度远高于 seed 级比较（NEU-Seg seed 级 sd = 0.498 mIoU）。
  2) 跨检查点聚合：NEU-Seg 上 DP-SAM（3 seed）与 DeepLabV3-R50（3 来源）在
     每个 a 档的 ΔmIoU mean ± sd，判断效应是否依赖某个特定权重。
  3) 跨数据集：GC10-DET / Magnetic-Tile 的外推。

用法：
    python tools/analyze_x4.py
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.join("outputs", "paper", "X4_unsharp")

# tag -> (分组, 展示名, 模型族)
GROUPS = {
    "neu_dpsam_s42": ("NEU-Seg / DP-SAM", "seed 42", "SAM-PEFT"),
    "neu_dpsam_s0": ("NEU-Seg / DP-SAM", "seed 0", "SAM-PEFT"),
    "neu_dpsam_s1": ("NEU-Seg / DP-SAM", "seed 1", "SAM-PEFT"),
    "neu_dl3_ref": ("NEU-Seg / DeepLabV3-R50", "E2 参考", "CNN"),
    "neu_dl3_e24": ("NEU-Seg / DeepLabV3-R50", "A3 e24", "CNN"),
    "neu_dl3_s123": ("NEU-Seg / DeepLabV3-R50", "E6 s123", "CNN"),
    "gc10_dpsam": ("GC10-DET / DP-SAM", "E3", "SAM-PEFT"),
    "gc10_dl3": ("GC10-DET / DeepLabV3-R50", "E3", "CNN"),
    "mt_dpsam": ("Magnetic-Tile / DP-SAM", "E3", "SAM-PEFT"),
    "mt_dl3": ("Magnetic-Tile / DeepLabV3-R50", "E3", "CNN"),
}


def load(tag, sub):
    fs = glob.glob(os.path.join(ROOT, tag, sub, "*.json"))
    if not fs:
        return None
    with open(fs[0], encoding="utf-8") as f:
        return json.load(f)


def load_clean(tag):
    # 实测落盘目录名是 clean_0（level=0 为 int），兼容两种写法
    return load(tag, "clean_0") or load(tag, "clean_0.0")


def levels_of(tag):
    """返回 [(a_float, subdir), ...]，按 a 升序；clean 单独取。"""
    base = os.path.join(ROOT, tag)
    out = []
    for d in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        m = re.match(r"^unsharp_([\d.]+)$", d)
        if m:
            out.append((float(m.group(1)), d))
    return sorted(out)


def paired(a, b, key="mIoU"):
    da = {r["name"]: r[key] for r in a}
    db = {r["name"]: r[key] for r in b}
    names = sorted(set(da) & set(db))
    x = np.array([da[n] for n in names], dtype=float)
    y = np.array([db[n] for n in names], dtype=float)
    d = y - x
    n = len(d)
    t, p_t = stats.ttest_rel(y, x)
    try:
        _, p_w = stats.wilcoxon(y, x)
    except ValueError:
        p_w = float("nan")
    sd = d.std(ddof=1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(2000, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": n, "mean_delta": float(d.mean()), "sd_delta": float(sd),
        "ci95_lo": float(lo), "ci95_hi": float(hi),
        "t": float(t), "p_t": float(p_t), "p_wilcoxon": float(p_w),
        "cohens_d": float(d.mean() / sd) if sd > 0 else float("nan"),
    }


def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def pfmt(p):
    if p is None:
        return "—"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.1e}"


def main():
    rows, agg, all_a = [], {}, set()
    for tag, (group, label, fam) in GROUPS.items():
        base = load_clean(tag)
        if base is None:
            print(f"[skip] {tag}（缺 clean 参照）")
            continue
        bm = base["metrics"]
        entry = {"tag": tag, "group": group, "label": label, "family": fam,
                 "dataset": base["dataset"], "model": base["model"],
                 "ckpt": base["ckpt"], "n": base["n_samples"],
                 "mIoU_clean": bm["mIoU"], "HD95_clean": bm["HD95"],
                 "a": {}}
        for a, sub in levels_of(tag):
            r = load(tag, sub)
            if r is None:
                continue
            m = r["metrics"]
            st = paired(base["per_image"], r["per_image"], "mIoU")
            sth = paired(base["per_image"], r["per_image"], "HD95")
            # 逐图配对：集合 mIoU 按面积加权，与逐图口径可以给出相反结论，
            # 故同时报告逐图 Δ 的中位数与"变好的图占比"。
            pa = {r["name"]: r["mIoU"] for r in base["per_image"]}
            pb = {r["name"]: r["mIoU"] for r in r["per_image"]}
            dd = np.array([pb[n] - pa[n] for n in pa])
            entry["a"][a] = {
                "mIoU": m["mIoU"], "HD95": m["HD95"],
                "d": m["mIoU"] - bm["mIoU"], "p": st["p_t"], "dz": st["cohens_d"],
                "ci": (st["ci95_lo"], st["ci95_hi"]),
                "dHD": m["HD95"] - bm["HD95"], "pHD": sth["p_t"],
                "img_mean": float(dd.mean()), "img_median": float(np.median(dd)),
                "img_sd": float(dd.std(ddof=1)),
                "frac_improved": float((dd > 0).mean()),
            }
            all_a.add(a)
        rows.append(entry)
        agg.setdefault(group, []).append(entry)

    a_list = sorted(all_a)

    # ---------- 输出 1：逐检查点 mIoU ----------
    print("# X4 免训练固定 unsharp：逐检查点 mIoU\n")
    hdr = "| 数据集 / 模型 | 检查点 | clean | " + " | ".join(f"a={a:g}" for a in a_list) + " |"
    print(hdr)
    print("|" + "---|" * (len(a_list) + 3))
    for e in rows:
        cells = []
        for a in a_list:
            v = e["a"].get(a)
            cells.append(fmt(v["mIoU"]) if v else "—")
        print(f"| {e['group']} | {e['label']} | {fmt(e['mIoU_clean'])} | " +
              " | ".join(cells) + " |")

    print("\n## 相对 clean 的 ΔmIoU（配对 n≈测试集规模）\n")
    print("| 数据集 / 模型 | 检查点 | " + " | ".join(f"Δa={a:g}" for a in a_list) + " |")
    print("|" + "---|" * (len(a_list) + 2))
    for e in rows:
        cells = []
        for a in a_list:
            v = e["a"].get(a)
            cells.append(f"{v['d']:+.2f} ({pfmt(v['p'])})" if v else "—")
        print(f"| {e['group']} | {e['label']} | " + " | ".join(cells) + " |")

    # ---------- 输出 1b：逐图口径（面积加权 vs 逐图多数） ----------
    print("\n## 逐图口径：Δ 中位数与「变好的图占比」\n")
    print("> 集合 mIoU 由混淆矩阵按像素累积，等于面积加权；逐图口径不等权。"
          "两者不一致时以「变好的图占比」是否过半为准。\n")
    print("| 数据集 / 模型 | 检查点 | " + " | ".join(f"a={a:g}（中位/占比）" for a in a_list) + " |")
    print("|" + "---|" * (len(a_list) + 2))
    for e in rows:
        cells = []
        for a in a_list:
            v = e["a"].get(a)
            cells.append(f"{v['img_median']:+.2f} / {100 * v['frac_improved']:.1f}%"
                         if v else "—")
        print(f"| {e['group']} | {e['label']} | " + " | ".join(cells) + " |")

    # ---------- 输出 2：跨检查点聚合 ----------
    print("\n## 跨检查点聚合（ΔmIoU mean ± sd，按 a 档）\n")
    print("| 数据集 / 模型 | 检查点数 | " + " | ".join(f"a={a:g}" for a in a_list) + " | 最优 a |")
    print("|" + "---|" * (len(a_list) + 3))
    for group, es in agg.items():
        cells, best = [], None
        for a in a_list:
            ds = [e["a"][a]["d"] for e in es if a in e["a"]]
            if not ds:
                cells.append("—")
                continue
            arr = np.array(ds)
            if len(arr) > 1:
                cells.append(f"{arr.mean():+.2f}±{arr.std(ddof=1):.2f}")
            else:
                cells.append(f"{arr.mean():+.2f}")
            if best is None or arr.mean() > best[1]:
                best = (a, arr.mean())
        print(f"| {group} | {len(es)} | " + " | ".join(cells) +
              f" | a={best[0]:g}" if best else " | —")

    # ---------- 落盘 ----------
    os.makedirs(os.path.join(ROOT, "_analysis"), exist_ok=True)
    out_csv = os.path.join(ROOT, "_analysis", "x4_unsharp_paired.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tag", "group", "label", "family", "dataset", "model",
                    "ckpt", "n", "mIoU_clean", "HD95_clean",
                    "a", "mIoU", "delta_mIoU", "p_t", "cohens_d",
                    "ci95_lo", "ci95_hi", "HD95", "delta_HD95", "p_t_HD95"])
        for e in rows:
            for a in sorted(e["a"]):
                v = e["a"][a]
                w.writerow([e["tag"], e["group"], e["label"], e["family"],
                            e["dataset"], e["model"], e["ckpt"], e["n"],
                            e["mIoU_clean"], e["HD95_clean"], a,
                            v["mIoU"], v["d"], v["p"], v["dz"],
                            v["ci"][0], v["ci"][1], v["HD95"], v["dHD"], v["pHD"]])
    print(f"\n[已写入] {out_csv}")


if __name__ == "__main__":
    main()
