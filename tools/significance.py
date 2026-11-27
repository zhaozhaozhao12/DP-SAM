# -*- coding: utf-8 -*-
"""
I 系列实验的统计检验与汇总（tools/significance.py）
=============================================================================
把逐图指标变成可引用的结论。三层分析：

    ① 退化效应检验    同一模型，某档位 vs 干净基线的配对比较
    ② 模型间检验      同一退化档位下，DP-SAM vs 各基线的配对比较
    ③ 尺寸可检出性    按缺陷尺寸桶汇总实例级召回率（I-5）

统计口径
-----------------------------------------------------------------------------
· **逐图配对**是核心。所有比较都在同一批测试图、按图名对齐后逐图作差，
  这样消除「图与图难度不同」带来的方差，灵敏度远高于比较两个聚合标量。
· 同时报告 paired t 与 Wilcoxon 符号秩。前者假设差值近似正态，后者不假设；
  两者结论一致时结论稳健，不一致时以 Wilcoxon 为准并注明。
· 报告 **Cohen's d（配对版）= 均值差 / 差值标准差** 与 bootstrap 95% CI，
  避免只报 p 值——大样本下再小的差异也会显著，效应量才是判断依据。
· 多重比较用 **Benjamini–Hochberg FDR** 校正。48 档 × 7 模型会产生
  数百次检验，不做校正必然出现假阳性。

用法
-----------------------------------------------------------------------------
    python tools/significance.py --dir outputs/paper/I --dataset NEU-Seg
    python tools/significance.py --dir outputs/paper/I --dataset NEU-Seg --ref dpsam
"""

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

BUCKET_ORDER = ["<32px", "32-64px", "64-96px", "96-128px", ">128px"]


# ---------------------------------------------------------------------------
# 统计核心
# ---------------------------------------------------------------------------
def paired_test(diffs, alpha=0.05, n_boot=2000, seed=42):
    """
    对逐图差值序列做完整推断。

    Args:
        diffs: 逐图差异（A - B），已按图名对齐
    Returns:
        dict：均值差、标准差、t/p、Wilcoxon/p、bootstrap CI、Cohen's d、MDE
    """
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return None
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1))
    se = sd_d / np.sqrt(n) if sd_d > 0 else 0.0

    # 配对 t 检验
    if sd_d > 0:
        t_stat = mean_d / se
        p_t = float(2 * stats.t.sf(abs(t_stat), n - 1))
    else:
        t_stat, p_t = (0.0, 1.0) if mean_d == 0 else (float("inf"), 0.0)

    # Wilcoxon 符号秩（差值恒为 0 时 scipy 会报错，单独兜底）
    try:
        if np.allclose(d, 0):
            p_w = 1.0
        else:
            _, p_w = stats.wilcoxon(d)
            p_w = float(p_w)
    except Exception:
        p_w = float("nan")

    # bootstrap 95% CI
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    ci_lo, ci_hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))

    # 配对效应量：Cohen's d 的配对版本
    d_cohen = mean_d / sd_d if sd_d > 0 else 0.0
    # 可检出最小差异（α=0.05, power=0.8 的正态近似系数 2.80）
    mde = 2.80 * se

    return {
        "n": n,
        "mean_diff": round(mean_d, 4),
        "sd_diff": round(sd_d, 4),
        "se": round(se, 4),
        "t": round(float(t_stat), 4),
        "p_t": float(f"{p_t:.6g}"),
        "p_wilcoxon": (float(f"{p_w:.6g}") if p_w == p_w else None),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "cohens_d": round(d_cohen, 4),
        "mde": round(mde, 4),
        # 判定：效应显著、且大于可检出阈值、且效应量不为微小
        "significant": bool(p_t < alpha and abs(mean_d) > mde and abs(d_cohen) >= 0.2),
    }


def bh_fdr(pvals, alpha=0.05):
    """Benjamini–Hochberg 校正，返回布尔拒绝数组。"""
    p = np.asarray([np.nan if v is None else v for v in pvals], dtype=np.float64)
    ok = np.isfinite(p)
    out = np.zeros(len(p), dtype=bool)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(pv)
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = ranked <= thresh
    if passed.any():
        kmax = np.where(passed)[0][-1]
        keep = np.zeros(m, dtype=bool)
        keep[order[:kmax + 1]] = True
        out[np.where(ok)[0]] = keep
    return out


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_all(root, dataset):
    """读取某数据集下全部结果，返回 {(corrupt, level, model): record}。"""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "*", f"{dataset}_*.json"))):
        try:
            with open(f, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
        except Exception as e:
            print(f"[WARN] 读取失败 {f}: {e}")
            continue
        out[(rec["corruption"], str(rec["level"]), rec["model"])] = rec
    return out


def per_image_index(rec, metric="mIoU"):
    """{图名: 指标值}，用于跨文件对齐。"""
    if not rec or "per_image" not in rec:
        return {}
    return {r["name"]: r[metric] for r in rec["per_image"] if metric in r}


def align(a, b):
    """按图名对齐两个 {name: value}，返回等长数组。"""
    keys = sorted(set(a) & set(b))
    return np.array([a[k] for k in keys]), np.array([b[k] for k in keys])


# ---------------------------------------------------------------------------
# 分析 ①：退化效应
# ---------------------------------------------------------------------------
def analyze_degradation(data, dataset, metric="mIoU"):
    """各模型在各退化档位 vs 干净基线的配对检验。"""
    models = sorted({k[2] for k in data})
    conds = sorted({(k[0], k[1]) for k in data if k[0] != "none"})
    rows = []
    for m in models:
        clean = data.get(("none", "0", m))
        if clean is None:
            continue
        base = per_image_index(clean, metric)
        for c, lv in conds:
            rec = data.get((c, lv, m))
            if rec is None:
                continue
            cur = per_image_index(rec, metric)
            a, b = align(cur, base)
            if len(a) < 2:
                continue
            r = paired_test(a - b)
            if r is None:
                continue
            r.update({
                "dataset": dataset, "model": m, "corruption": c, "level": lv,
                "mIoU_degraded": round(float(np.mean(a)), 3),
                "mIoU_clean": round(float(np.mean(b)), 3),
                "psnr": (rec.get("corruption_strength") or {}).get("PSNR"),
                "ssim": (rec.get("corruption_strength") or {}).get("SSIM"),
            })
            rows.append(r)
    if rows:
        for r, k in zip(rows, bh_fdr([r["p_t"] for r in rows])):
            r["significant_fdr"] = bool(k)
    return rows


# ---------------------------------------------------------------------------
# 分析 ②：模型间比较
# ---------------------------------------------------------------------------
def analyze_models(data, dataset, ref="dpsam", metric="mIoU"):
    """各退化档位下，参照模型 vs 其余模型的配对检验。"""
    models = sorted({k[2] for k in data})
    others = [m for m in models if m != ref]
    conds = sorted({(k[0], k[1]) for k in data})
    rows = []
    for c, lv in conds:
        rec_ref = data.get((c, lv, ref))
        if rec_ref is None:
            continue
        base = per_image_index(rec_ref, metric)
        for m in others:
            rec = data.get((c, lv, m))
            if rec is None:
                continue
            cur = per_image_index(rec, metric)
            a, b = align(base, cur)          # ref - other
            if len(a) < 2:
                continue
            r = paired_test(a - b)
            if r is None:
                continue
            r.update({
                "dataset": dataset, "corruption": c, "level": lv,
                "model_ref": ref, "model_other": m,
                "mIoU_ref": round(float(np.mean(a)), 3),
                "mIoU_other": round(float(np.mean(b)), 3),
            })
            rows.append(r)
    if rows:
        for r, k in zip(rows, bh_fdr([r["p_t"] for r in rows])):
            r["significant_fdr"] = bool(k)
    return rows


# ---------------------------------------------------------------------------
# 分析 ③：尺寸可检出性（I-5）
# ---------------------------------------------------------------------------
def analyze_size_buckets(data, dataset):
    """按缺陷尺寸桶汇总实例级召回率。"""
    rows = []
    for (c, lv, m), rec in sorted(data.items()):
        pi = rec.get("per_image") or []
        agg = defaultdict(lambda: [0, 0])         # bucket -> [总数, 检出数]
        px = defaultdict(list)
        for r in pi:
            for it in r.get("instances", []):
                b = it["bucket"]
                agg[b][0] += 1
                agg[b][1] += int(bool(it["detected"]))
                px[b].append(it["px_recall"])
        for b in BUCKET_ORDER:
            if b not in agg:
                continue
            n, k = agg[b]
            rows.append({
                "dataset": dataset, "model": m, "corruption": c, "level": lv,
                "bucket": b, "n_instances": n, "n_detected": k,
                "recall_pct": (round(100.0 * k / n, 2) if n else None),
                "mean_px_recall": (round(float(np.mean(px[b])), 4) if px[b] else None),
            })
    return rows


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        print(f"[WARN] 无数据，跳过 {path}")
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[OK] {path}  ({len(rows)} 行)")


def main():
    p = argparse.ArgumentParser("I 系列统计检验")
    p.add_argument("--dir", type=str, default="outputs/paper/I")
    p.add_argument("--dataset", type=str, default="NEU-Seg")
    p.add_argument("--ref", type=str, default="dpsam")
    p.add_argument("--metric", type=str, default="mIoU")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    data = load_all(args.dir, args.dataset)
    if not data:
        print(f"[!] 在 {args.dir} 下未找到 {args.dataset} 的结果")
        return 1

    print("=" * 78)
    print(f"I 系列统计检验 — {args.dataset}：{len(data)} 条结果")
    print("=" * 78)

    r1 = analyze_degradation(data, args.dataset, args.metric)
    r2 = analyze_models(data, args.dataset, args.ref, args.metric)
    r3 = analyze_size_buckets(data, args.dataset)

    out_dir = args.out or os.path.join(args.dir, "_analysis")
    write_csv(os.path.join(out_dir, f"{args.dataset}_degradation_paired.csv"), r1)
    write_csv(os.path.join(out_dir, f"{args.dataset}_model_paired.csv"), r2)
    write_csv(os.path.join(out_dir, f"{args.dataset}_size_buckets.csv"), r3)

    print("\n【退化效应】各模型在每个算子下衰减最猛的一档")
    print(f"  {'模型':<17}{'算子':<16}{'档位':>7}{'干净':>8}{'退化后':>8}{'Δ':>8}{'显著':>7}")
    if r1:
        best = {}
        for r in r1:
            k = (r["model"], r["corruption"])
            if k not in best or abs(r["mean_diff"]) > abs(best[k]["mean_diff"]):
                best[k] = r
        for (m, c), r in sorted(best.items()):
            print(f"  {m:<17}{c:<16}{str(r['level']):>7}"
                  f"{r['mIoU_clean']:>8.2f}{r['mIoU_degraded']:>8.2f}"
                  f"{r['mean_diff']:>8.2f}{str(r['significant_fdr']):>7}")

    if r2:
        print(f"\n【模型间】干净条件下 {args.ref} 相对各基线的差距")
        for r in sorted([x for x in r2 if x["corruption"] == "none"],
                        key=lambda x: -x["mean_diff"]):
            print(f"  vs {r['model_other']:<17} Δ={r['mean_diff']:>7.2f}  "
                  f"d={r['cohens_d']:>6.3f}  p={r['p_t']:.2e}  显著={r['significant_fdr']}")

        print(f"\n【交叉检测】{args.ref} 干净时落后、退化后反超的算例")
        cl = {r["model_other"]: r["mean_diff"] for r in r2 if r["corruption"] == "none"}
        found = False
        for r in r2:
            if r["corruption"] == "none":
                continue
            m = r["model_other"]
            if m in cl and cl[m] < 0 and r["mean_diff"] > 0 and r["significant_fdr"]:
                print(f"  {r['corruption']:<15} 档位 {str(r['level']):>6} vs {m:<17}"
                      f" Δ {cl[m]:>7.2f} → {r['mean_diff']:>7.2f}")
                found = True
        if not found:
            print("  未检测到显著交叉")

    if r3:
        print("\n【尺寸可检出性】干净条件下各模型的分桶召回率")
        print("  {:<17}".format("模型") + "".join(f"{b:>10}" for b in BUCKET_ORDER))
        for m in sorted({r["model"] for r in r3}):
            line = f"  {m:<17}"
            for b in BUCKET_ORDER:
                hit = [r for r in r3 if r["model"] == m and r["bucket"] == b
                       and r["corruption"] == "none"]
                line += (f"{hit[0]['recall_pct']:>9.1f}%" if hit else f"{'-':>10}")
            print(line)

    print(f"\n[OK] 分析完成，结果在 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
