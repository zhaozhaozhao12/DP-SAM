"""I 系列实验结果的论文级汇总。

读取 outputs/paper/I/<条件>/<Dataset>_<model>.json，产出：

  Table A  退化矩阵：每个算子每个档位 × 每个模型的数据集级 mIoU
  Table B  鲁棒性汇总：每个模型的平均衰减、最差衰减、加权平均、PSNR 归一化韧性
  Table C  交叉分析：DP-SAM 相对各基线的差值随退化程度的变化（找 Δ 符号翻转点）
  Table D  边界/形状指标：各模型在干净与代表性退化档下的 BIoU / HD95
  Fig      四条主要退化曲线（含全部 7 模型）

同时导出 CSV，便于正文制表。

用法：
    python tools/make_i_report.py --dir outputs/paper/I --dataset NEU-Seg
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402

# 画图用英文名，避免中文字体缺失
MODEL_ORDER = ["dpsam", "deeplabv3_r50", "unet", "fcn_r50",
               "segformer_b0", "deeplabv3_mbv3", "lraspp_mbv3"]

MODEL_LABEL = {
    "dpsam": "DP-SAM",
    "deeplabv3_r50": "DeepLabV3-R50",
    "unet": "U-Net",
    "fcn_r50": "FCN-R50",
    "segformer_b0": "SegFormer-B0",
    "deeplabv3_mbv3": "DeepLabV3-MBV3",
    "lraspp_mbv3": "LRASPP-MBV3",
}

# 用于曲线 x 轴的「名义强度」：等级本身，配合 LABEL 显示。
# 列表顺序 = 名义强度递增，供交叉点分析使用（零退化档单列）。
AXIS = {
    "illumination": ("Illumination offset $\\delta$", [-0.45, -0.30, -0.15, 0.15, 0.30, 0.45]),
    "gaussian_noise": ("Gaussian noise $\\sigma$ (0-255)", [5, 10, 20, 35, 50]),
    "stripe_noise": ("Stripe amplitude", [10, 20, 40]),
    "salt_pepper": ("Salt-and-pepper ratio", [0.01, 0.02, 0.03, 0.05]),
    "jpeg": ("JPEG quality $Q$ (lower = worse)", [75, 50, 30]),
    "bitdepth": ("Bit depth (lower = worse)", [7, 6, 5]),
    "brightness": ("Illumination gain $\\alpha$", [0.5, 0.75, 1.5, 2.0]),
    "gamma": ("Gamma $\\gamma$", [0.6, 0.8, 1.25, 1.6]),
    "contrast": ("Contrast factor $c$", [0.4, 0.8, 1.25, 1.6]),
    # I-1：分辨率/插值轴。同一 Src 降采样倍数下只差上采样核，
    # 用来把「信息丢失」与「插值伪影」两个因素分离。
    "resolution": ("Scale $s$ (AREA$\\downarrow$+CUBIC$\\uparrow$)",
                   [0.75, 0.5, 0.35, 0.25]),
    "resolution_nearest": ("Scale $s$ (AREA$\\downarrow$+NEAREST$\\uparrow$)",
                           [0.5, 0.35, 0.25]),
}

# 零退化档：与 none 应给出逐像素一致的预测（自一致性校验用）
ZERO_LEVELS = {"illumination": 0.0, "gaussian_noise": 0, "salt_pepper": 0,
               "stripe_noise": 0, "jpeg": 95, "bitdepth": 8,
               "brightness": 1.0, "gamma": 1.0, "contrast": 1.0,
               "resolution": 1.0}

# 论文中重点报告的四条成像轴
MAIN_AXES = ["illumination", "gaussian_noise", "stripe_noise", "salt_pepper"]


def _load(root: str, dataset: str):
    """返回 {(corruption, level, model): record}。"""
    out = {}
    for f in glob.glob(os.path.join(root, "*", f"{dataset}_*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        key = (d.get("corruption", "none"), _canon(d.get("level", 0)), d.get("model"))
        out[key] = d
    return out


def _canon(v):
    """把读入的 level 统一成 float/int，便于与 AXIS 里的等级做相等比较。"""
    try:
        f = float(v)
        return int(f) if f.is_integer() else round(f, 3)
    except Exception:
        return v


def _miou(rec):
    return rec["metrics"]["mIoU"]


# ---------------------------------------------------------------- Table A
def table_a(recs, models):
    """每个条件一行，每模型一列的数据集级 mIoU。"""
    rows = []
    conds = sorted({(c, l) for c, l, m in recs}, key=lambda x: (x[0], str(x[1])))
    for c, l in conds:
        row = {"corruption": c, "level": l}
        for m in models:
            r = recs.get((c, l, m))
            row[m] = round(_miou(r), 2) if r else None
        rows.append(row)
    return rows


# ---------------------------------------------------------------- Table B
def table_b(recs, models):
    """鲁棒性汇总：相对干净基线的衰减统计。"""
    clean = {m: _miou(recs[("none", 0, m)]) for m in models if ("none", 0, m) in recs}
    out = []
    for m in models:
        if m not in clean:
            continue
        base = clean[m]
        drops, psnrs, mic = [], [], []
        for (c, l, mm), r in recs.items():
            if mm != m or c == "none":
                continue
            d = _miou(r)
            mic.append(d)
            drops.append(base - d)                      # 正 = 性能损失
            st = r.get("corruption_strength") or {}
            if st.get("PSNR"):
                psnrs.append(st["PSNR"])
        if not drops:
            continue
        out.append({
            "model": m,
            "clean_mIoU": round(base, 2),
            "mean_degraded_mIoU": round(float(np.mean(mic)), 2),
            "mean_drop": round(float(np.mean(drops)), 2),
            "worst_drop": round(float(np.max(drops)), 2),
            "median_drop": round(float(np.median(drops)), 2),
            # 韧性 = 平均每 dB 退化的 mIoU 损失，越小越鲁棒
            "drop_per_PSNR_dB": (round(float(np.mean(drops)) /
                                       (np.mean(psnrs) if psnrs else np.nan), 3)
                                 if psnrs else None),
        })
    out.sort(key=lambda r: r["mean_drop"])
    return out, clean


# ---------------------------------------------------------------- Table C
def table_c(recs, models, ref="dpsam"):
    """DP-SAM 相对各基线的差值随退化的变化，找出符号翻转点。"""
    base = {m: _miou(recs[("none", 0, m)]) for m in models if ("none", 0, m) in recs}
    res = []
    for other in models:
        if other == ref or other not in base or ref not in base:
            continue
        d0 = base[ref] - base[other]
        series = []
        for (c, l, m), r in sorted(recs.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            if m != ref or c == "none":
                continue
            rr = recs.get((c, l, other))
            if not rr:
                continue
            series.append((c, l, _miou(r) - _miou(rr)))
        best = max(series, key=lambda x: x[2]) if series else None
        # 翻转点：第一个 Δ 由负转正（干净时为负）的档位
        cross = None
        if d0 < 0:
            for c, l, dv in series:
                if dv > 0:
                    cross = (c, l, dv)
                    break
        res.append({
            "baseline": other,
            "delta_clean": round(d0, 2),
            "delta_mean": round(float(np.mean([s[2] for s in series])), 2),
            "delta_best": round(best[2], 2) if best else None,
            "best_cond": f"{best[0]}={best[1]}" if best else "-",
            "crossover": f"{cross[0]}={cross[1]}" if cross else "—",
            "crossover_delta": round(cross[2], 2) if cross else None,
            "n_conditions": len(series),
            "n_dpsam_wins": sum(1 for s in series if s[2] > 0),
        })
    res.sort(key=lambda r: -r["delta_mean"])
    return res


# ---------------------------------------------------------------- Table D
def table_d(recs, models, conditions):
    """边界与形状指标随退化的变化。"""
    cols = ["mIoU", "BIoU", "HD95"]
    rows = []
    for c, l in conditions:
        for m in models:
            r = recs.get((c, l, m))
            if not r:
                continue
            rows.append({
                "corruption": c, "level": l, "model": m,
                **{k: round(r["metrics"][k], 2) for k in cols},
            })
    return rows


# ---------------------------------------------------------------- Figure
def make_figure(recs, models, out_png, picks=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                     # pragma: no cover
        print(f"[WARN] 无法绘图（{e}）")
        return None

    picks = picks or MAIN_AXES
    fig, axes = plt.subplots(1, len(picks), figsize=(4.0 * len(picks), 3.4))
    axes = list(np.atleast_1d(axes))
    for ax, name in zip(axes, picks):
        xlabel, levels = AXIS[name]
        ticks = ["clean"] + [str(x) for x in levels]
        for m in models:
            ys = []
            clean = recs.get(("none", 0, m))
            ys.append(_miou(clean) if clean else np.nan)
            for lv in levels:
                r = recs.get((name, _canon(lv), m))
                ys.append(_miou(r) if r else np.nan)
            if np.all(np.isnan(ys)):
                continue
            lw = 2.6 if m == "dpsam" else 1.3
            ls = "-" if m == "dpsam" else "--"
            ax.plot(range(len(ys)), ys, lw=lw, ls=ls, marker="o", ms=3.5,
                    label=MODEL_LABEL.get(m, m), alpha=0.95 if m == "dpsam" else 0.75)
        ax.set_xticks(range(len(ticks)))
        ax.set_xticklabels(ticks, fontsize=7, rotation=30, ha="right")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("mIoU (%)", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [i for i, lb in enumerate(labels)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=min(7, len(order)), fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 曲线图 {out_png}")
    return out_png


# ---------------------------------------------------------------- Table E
def table_e(recs, models, conditions):
    """逐尺寸桶的缺陷召回率（I-5）。"""
    buckets = ["<32px", "32-64px", "64-96px", "96-128px", ">128px"]
    rows = []
    for c, l in conditions:
        for m in models:
            r = recs.get((c, l, m))
            if not r:
                continue
            agg = {b: [0, 0] for b in buckets}
            for img in r.get("per_image", []):
                for it in img.get("instances", []):
                    b = it.get("bucket")
                    if b not in agg:
                        continue
                    agg[b][0] += 1
                    if it.get("detected"):
                        agg[b][1] += 1
            row = {"corruption": c, "level": l, "model": m}
            for b in buckets:
                n, k = agg[b]
                row[b] = round(100.0 * k / n, 1) if n else None
                row[f"n{b}"] = n
            rows.append(row)
    return rows, buckets


# ---------------------------------------------------------------- Table G
def table_g(recs, models, levels=(0.5, 0.35, 0.25)):
    """
    I-1 插值核对照。

    同一降采样倍数 s 下，两条路径只有上采样核不同：
    AREA↓+CUBIC↑ vs AREA↓+NEAREST↑。差值若在某个模型上显著，说明该模型
    对插值伪影（锯齿/块状效应）敏感，而非单纯对分辨率下降敏感。
    """
    rows = []
    for lv in levels:
        for m in models:
            rc = recs.get(("resolution", _canon(lv), m))
            rn = recs.get(("resolution_nearest", _canon(lv), m))
            clean = recs.get(("none", 0, m))
            if not rc or not rn:
                continue
            mc, mn = _miou(rc), _miou(rn)
            base = _miou(clean) if clean else None
            rows.append({
                "level": lv, "model": m,
                "mIoU_cubic": round(mc, 2),
                "mIoU_nearest": round(mn, 2),
                "delta_nearest_cubic": round(mn - mc, 2),
                "drop_cubic": round(base - mc, 2) if base is not None else None,
                "drop_nearest": round(base - mn, 2) if base is not None else None,
                "PSNR_cubic": (rc.get("corruption_strength") or {}).get("PSNR"),
                "PSNR_nearest": (rn.get("corruption_strength") or {}).get("PSNR"),
            })
    return rows


# ---------------------------------------------------------------- 自一致性
def self_consistency(recs, models):
    """零退化档应与 clean 完全一致（验证注入的确定性）。"""
    out = []
    for m in models:
        clean = recs.get(("none", 0, m))
        if not clean:
            continue
        for c, lv in ZERO_LEVELS.items():
            r = recs.get((c, _canon(lv), m))
            if not r:
                continue
            out.append({"model": m, "condition": f"{c}={lv}",
                        "clean_mIoU": round(_miou(clean), 4),
                        "zero_mIoU": round(_miou(r), 4),
                        "abs_diff": round(abs(_miou(clean) - _miou(r)), 6),
                        "identical": abs(_miou(clean) - _miou(r)) < 1e-9})
    return out


# ---------------------------------------------------------------- Table C2
def table_c2(recs, models, ref="dpsam", axes=None):
    """按算子族展开的交叉分析：Δ 随名义强度递变。"""
    base = {m: _miou(recs[("none", 0, m)]) for m in models if ("none", 0, m) in recs}
    out = []
    for name in (axes or MAIN_AXES):
        _, levels = AXIS[name]
        for other in models:
            if other == ref or other not in base or ref not in base:
                continue
            d0 = base[ref] - base[other]
            seq = []
            for lv in levels:
                rr = recs.get((name, _canon(lv), ref))
                ro = recs.get((name, _canon(lv), other))
                if rr and ro:
                    seq.append((lv, _miou(rr) - _miou(ro)))
            if not seq:
                continue
            cross = next((f"{name}={lv}" for lv, d in seq if d > 0), "—") if d0 < 0 else "clean>=0"
            out.append({
                "axis": name,
                "baseline": other,
                "delta_clean": round(d0, 2),
                "delta_at_levels": " · ".join(f"{lv}:{d:+.2f}" for lv, d in seq),
                "delta_last": round(seq[-1][1], 2),
                "gain_from_clean": round(seq[-1][1] - d0, 2),
                "crossover_in_axis": cross,
            })
    return out


# ---------------------------------------------------------------- IO
def _dump_csv(rows, path, header=None):
    if not rows:
        return
    keys = header or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] {path}  ({len(rows)} 行)")


def _md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            f = fmt.get(c)
            cells.append(f(v) if (f and v is not None) else ("—" if v is None else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/paper/I")
    ap.add_argument("--dataset", default="NEU-Seg")
    ap.add_argument("--out-dir", default="outputs/paper/tables")
    ap.add_argument("--fig-dir", default="outputs/paper/figures")
    ap.add_argument("--axes", default="all", choices=["main", "all"],
                    help="C2 表覆盖的成像轴：all=含分辨率/插值轴（默认）")
    args = ap.parse_args()

    recs = _load(args.dir, args.dataset)
    models = [m for m in MODEL_ORDER
              if any(mm == m for _, _, mm in recs)]
    extra = sorted({mm for _, _, mm in recs} - set(models))
    models += extra
    print(f"[Info] 载入 {len(recs)} 条结果，{len(models)} 个模型：{models}")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    ds = args.dataset

    # ---- A：退化矩阵 ----
    a = table_a(recs, models)
    _dump_csv(a, os.path.join(args.out_dir, f"{ds}_A_degradation_matrix.csv"),
              ["corruption", "level"] + models)

    # ---- B：鲁棒性汇总 ----
    b, clean = table_b(recs, models)
    _dump_csv(b, os.path.join(args.out_dir, f"{ds}_B_robustness.csv"))

    # ---- C：交叉分析 ----
    c = table_c(recs, models)
    _dump_csv(c, os.path.join(args.out_dir, f"{ds}_C_crossover.csv"))

    # ---- C2：按算子族展开的交叉 ----
    axes = list(AXIS) if args.axes == "all" else None
    c2 = table_c2(recs, models, axes=axes)
    _dump_csv(c2, os.path.join(args.out_dir, f"{ds}_C2_crossover_by_axis.csv"))

    # ---- D：代表性条件下的边界指标 ----
    reps = [("none", 0), ("illumination", -0.3), ("gaussian_noise", 20),
            ("stripe_noise", 20), ("salt_pepper", 0.03), ("jpeg", 30),
            ("resolution", 0.5), ("resolution_nearest", 0.5)]
    d = table_d(recs, models, reps)
    _dump_csv(d, os.path.join(args.out_dir, f"{ds}_D_boundary.csv"))

    # ---- E：尺寸桶召回 ----
    e, buckets = table_e(recs, models, reps)
    _dump_csv(e, os.path.join(args.out_dir, f"{ds}_E_size_recall.csv"))

    # ---- G：插值核对照（I-1）----
    g = table_g(recs, models)
    _dump_csv(g, os.path.join(args.out_dir, f"{ds}_G_interpolation.csv"))

    # ---- 自一致性 ----
    sc = self_consistency(recs, models)
    _dump_csv(sc, os.path.join(args.out_dir, f"{ds}_F_self_consistency.csv"))

    # ---- 图 ----
    make_figure(recs, models, os.path.join(args.fig_dir, f"{ds}_degradation_curves.png"))
    make_figure(recs, models, os.path.join(args.fig_dir, f"{ds}_degradation_curves_full.png"),
                picks=["illumination", "gaussian_noise", "stripe_noise", "salt_pepper",
                       "jpeg", "bitdepth", "gamma", "contrast"])
    make_figure(recs, models, os.path.join(args.fig_dir, f"{ds}_resolution_curves.png"),
                picks=["resolution", "resolution_nearest"])

    # ---- Markdown 简报 ----
    lines = [
        f"# I 系列结果汇总 — {ds}", "",
        f"共 {len(recs)} 条评估结果，{len(models)} 个模型 × "
        f"{len({(cc, ll) for cc, ll, _ in recs})} 个成像条件。",
        "",
        "## 干净基线（数据集级 mIoU，混淆矩阵口径）", "",
        _md_table([{"model": MODEL_LABEL.get(m, m),
                    "clean_mIoU": f"{clean[m]:.2f}"} for m in models if m in clean],
                  ["model", "clean_mIoU"]),
        "",
        "## 鲁棒性汇总（按平均衰减升序，越靠前越鲁棒）", "",
        _md_table([{**r, "model": MODEL_LABEL.get(r["model"], r["model"])} for r in b],
                  ["model", "clean_mIoU", "mean_degraded_mIoU", "mean_drop",
                   "worst_drop", "median_drop", "drop_per_PSNR_dB"]),
        "",
        "## DP-SAM 相对基线的差值变化（正 = DP-SAM 占优）", "",
        _md_table([{**r, "baseline": MODEL_LABEL.get(r["baseline"], r["baseline"])}
                   for r in c],
                  ["baseline", "delta_clean", "delta_mean", "delta_best",
                   "best_cond", "crossover", "crossover_delta", "n_dpsam_wins"]),
        "",
        "> `crossover` 为 Δ 首次由负转正的退化档位；`n_dpsam_wins` 为 DP-SAM 胜出的条件数"
        f"（共 {max([r['n_conditions'] for r in c], default=0)} 个退化条件）。",
        "",
        "## 按成像轴的交叉展开（Δ = DP-SAM − 基线，逐档列出）", "",
        _md_table([{**r, "baseline": MODEL_LABEL.get(r["baseline"], r["baseline"])}
                   for r in c2],
                  ["axis", "baseline", "delta_clean", "delta_at_levels",
                   "delta_last", "gain_from_clean", "crossover_in_axis"]),
        "",
        "## 代表性条件下的 mIoU / BIoU / HD95", "",
        _md_table([{**r, "model": MODEL_LABEL.get(r["model"], r["model"]),
                    "corruption": f"{r['corruption']}={r['level']}"} for r in d],
                  ["corruption", "model", "mIoU", "BIoU", "HD95"]),
        "",
        "## 逐尺寸桶缺陷召回率（%）", "",
        _md_table([{**r, "model": MODEL_LABEL.get(r["model"], r["model"]),
                    "corruption": f"{r['corruption']}={r['level']}"} for r in e],
                  ["corruption", "model"] + buckets),
        "",
        "## 分辨率与插值核对照（I-1）", "",
        "同一降采样倍数下只差上采样核：CUBIC vs NEAREST。"
        "`delta_nearest_cubic` 为负表示最近邻插值的锯齿/块状伪影带来额外损失。", "",
        _md_table([{**r, "model": MODEL_LABEL.get(r["model"], r["model"])} for r in g],
                  ["level", "model", "mIoU_cubic", "mIoU_nearest",
                   "delta_nearest_cubic", "drop_cubic", "drop_nearest",
                   "PSNR_cubic", "PSNR_nearest"]),
        "",
        "## 零退化档自一致性（应与 clean 完全一致）", "",
        _md_table(sc, ["model", "condition", "clean_mIoU", "zero_mIoU",
                       "abs_diff", "identical"]),
        "",
    ]
    md = os.path.join(args.out_dir, f"{ds}_I_series_report.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] {md}")

    # ---- 控制台摘要 ----
    bad = [r for r in sc if not r["identical"]]
    print(f"\n[自一致性] {len(sc) - len(bad)}/{len(sc)} 项通过"
          + (f"；异常：{bad[:3]}" if bad else "（零退化档与 clean 完全一致 ✓）"))
    print("\n【鲁棒性】")
    for r in b:
        print(f"  {MODEL_LABEL.get(r['model'], r['model']):18s} 干净 {r['clean_mIoU']:6.2f}"
              f"  平均降 {r['mean_drop']:6.2f}  最差降 {r['worst_drop']:6.2f}")
    print("\n【DP-SAM 相对基线】")
    for r in c:
        print(f"  vs {MODEL_LABEL.get(r['baseline'], r['baseline']):18s}"
              f" 干净 {r['delta_clean']:+7.2f} → 平均 {r['delta_mean']:+7.2f}"
              f"  最佳 {r['delta_best']:+7.2f} ({r['best_cond']})"
              f"  胜出 {r['n_dpsam_wins']}/{r['n_conditions']}")

    if g:
        print("\n【插值核对照 Δ = NEAREST − CUBIC】")
        for r in g:
            print(f"  s={r['level']:<5} {MODEL_LABEL.get(r['model'], r['model']):18s}"
                  f" cubic {r['mIoU_cubic']:6.2f}  nearest {r['mIoU_nearest']:6.2f}"
                  f"  Δ {r['delta_nearest_cubic']:+6.2f}")


if __name__ == "__main__":
    main()
