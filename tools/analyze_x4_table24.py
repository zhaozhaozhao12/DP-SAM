"""Section 5.10 audit: per-image paired statistics and per-class response.

Produces the numbers for Table 24 (per-image / per-class audit of the unsharp
intervention) together with paired t-tests and Wilcoxon signed-rank tests on the
per-image differences, so that the manuscript can report p-values in addition to
mean +/- std.
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False
    print("scipy 不可用，跳过 p 值计算")

ROOT = "outputs/paper/X4_unsharp"
TAGS = ["neu_dpsam_s42", "neu_dpsam_s0", "neu_dpsam_s1"]
LEVELS = ["unsharp_0.5", "unsharp_1.0", "unsharp_2.0", "unsharp_3.0", "unsharp_4.0"]
CLASSES = ["background", "inclusion", "patch", "scratch"]


def load(tag, sub):
    fs = glob.glob(os.path.join(ROOT, tag, sub, "*.json"))
    if not fs:
        return None
    with open(fs[0], encoding="utf-8") as f:
        return json.load(f)


def sgn(d):
    """two-sided sign of the median via Wilcoxon / t-test on paired differences"""
    out = {}
    if not HAVE_SCIPY:
        return out
    if len(d) > 1 and np.std(d) > 0:
        t = sps.ttest_1samp(d, 0.0, alternative="two-sided")
        w = sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        out["p_t"] = float(t.pvalue)
        out["p_w"] = float(w.pvalue)
    else:
        out["p_t"] = float("nan")
        out["p_w"] = float("nan")
    return out


print("=" * 92)
print("Table 24  逐图 / 逐类审计：DP-SAM @ NEU-Seg, 12-epoch, 3 个独立权重")
print("=" * 92)
print(f"{'a':>5s} {'agg Δ':>7s} {'imgΔ mean':>9s} {'median':>8s} {'sd':>7s} "
      f"{'improved%':>10s} {'HD95 Δ':>8s} {'incl':>7s} {'patch':>7s} {'scratch':>8s} {'p(t)':>9s}")
print("-" * 92)

rows24 = []
for lv in LEVELS:
    a = lv.split("_")[1]
    aggs, hd, means, meds, sds, imps = [], [], [], [], [], []
    percls = {c: [] for c in CLASSES}
    allpairs = []
    for tag in TAGS:
        b = load(tag, "clean_0") or load(tag, "clean_0.0")
        c = load(tag, lv)
        if b is None or c is None:
            continue
        aggs.append(c["metrics"]["mIoU"] - b["metrics"]["mIoU"])
        hd.append(c["metrics"]["HD95"] - b["metrics"]["HD95"])
        pb = {r["name"]: r["mIoU"] for r in b["per_image"]}
        pc = {r["name"]: r["mIoU"] for r in c["per_image"]}
        d = np.array([pc[n] - pb[n] for n in pb])
        means.append(d.mean()); meds.append(np.median(d))
        sds.append(d.std(ddof=1)); imps.append(100.0 * (d > 0).mean())
        allpairs.append(d)
        bg = b["metrics"].get("per_class_IoU", [])
        cg = c["metrics"].get("per_class_IoU", [])
        for k, cls in enumerate(CLASSES):
            if k < len(bg) and k < len(cg):
                percls[cls].append(cg[k] - bg[k])

    pool = np.concatenate(allpairs)
    p = sgn(pool)
    row = {
        "a": a,
        "agg": float(np.mean(aggs)), "hd": float(np.mean(hd)),
        "mean": float(np.mean(means)), "med": float(np.mean(meds)),
        "sd": float(np.mean(sds)), "imp": float(np.mean(imps)),
        "cls": {c: (float(np.min(percls[c])), float(np.max(percls[c]))) for c in
                CLASSES if percls[c]},
        "p_t": p.get("p_t", float("nan")), "p_w": p.get("p_w", float("nan")),
    }
    rows24.append(row)
    print(f"{a:>5s} {row['agg']:+7.2f} {row['mean']:+9.2f} {row['med']:+8.2f} "
          f"{row['sd']:7.2f} {row['imp']:9.1f}% {row['hd']:+8.2f} "
          f"{np.mean(percls['inclusion']):+7.2f} {np.mean(percls['patch']):+7.2f} "
          f"{np.mean(percls['scratch']):+8.2f} {row['p_t']:9.2g}")
print("-" * 92)

print()
print("逐类增益区间（3 权重 min ~ max）:")
for c in CLASSES[1:]:
    lo = [row["cls"].get(c) for row in rows24 if row["cls"].get(c)]
    print(f"  {c:10s} " + "   ".join(
        f"a={row['a']:>4s}: [{row['cls'][c][0]:+.2f},{row['cls'][c][1]:+.2f}]"
        for row in rows24 if row["cls"].get(c)))

print()
print("每个权重单独的逐图中位数（验证方向一致）:")
for tag in TAGS:
    b = load(tag, "clean_0") or load(tag, "clean_0.0")
    out = []
    for lv in LEVELS:
        c = load(tag, lv)
        if b is None or c is None:
            continue
        pb = {r["name"]: r["mIoU"] for r in b["per_image"]}
        pc = {r["name"]: r["mIoU"] for r in c["per_image"]}
        d = np.array([pc[n] - pb[n] for n in pb])
        out.append(f"a={lv.split('_')[1]}: {np.median(d):+.2f}/{100*(d>0).mean():.0f}%")
    print(f"  {tag:16s} " + "  ".join(out))

with open("outputs/paper/X4_unsharp/_analysis/table24_audit.json", "w",
          encoding="utf-8") as f:
    json.dump(rows24, f, ensure_ascii=False, indent=2)
print("\n已写出 outputs/paper/X4_unsharp/_analysis/table24_audit.json")
