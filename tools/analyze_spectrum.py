"""I-7 频域分析：把「成像退化」与「模型失效」都投影到空间频率轴上。

回答三个问题：

  Q1  每种退化攻击的是哪个频带？
      → 对每个 算子×档位，计算退化前后各径向频带的能量变化（band SNR），
        给出「退化指纹」。预期：照度偏移集中在低频，噪声/条纹/椒盐集中高频。

  Q2  DP-SAM 的鲁棒性优势是否来自高频抑制？
      → 对每张测试图算高频能量占比 HF、梯度密度、缺陷面积；
        与逐图性能损失 ΔDice 做 Spearman 相关，分模型比较。
        预期（H3）：基线的高频图损失更大（正相关），DP-SAM 的相关更弱。

  Q3  退化引起的高频投入量能否预测 DP-SAM 相对基线的增益？
      → 以「算子×档位」为单位，回归 高频能量衰减  vs  ΔΔmIoU（DP-SAM − 基线）。

输出：outputs/paper/spectrum/ 下的 CSV + 图 + 简报。

用法：
    python tools/analyze_spectrum.py --dataset NEU-Seg --n 840
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402
from scipy import stats                                       # noqa: E402

sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys                                                    # noqa: E402
sys.path.insert(0, sys_path)

from dpsam.data.corruptions import (CORRUPTIONS, ENHANCEMENTS,  # noqa: E402
                                    apply_corruption)

# 径向频带的归一化频率边界（0 = DC，1 = Nyquist）
BANDS = {
    "low":  (0.00, 0.10),
    "mid":  (0.10, 0.30),
    "high": (0.30, 0.60),
    "vhigh": (0.60, 1.00),
}

# 各算子的「恒等档」——不是退化，不进入指纹与回归
IDENTITY = {"illumination": 0.0, "brightness": 1.0, "gamma": 1.0, "contrast": 1.0,
            "gaussian_noise": 0, "salt_pepper": 0, "stripe_noise": 0,
            "jpeg": 95, "bitdepth": 8,
            "resolution": 1.0, "resolution_nearest": 1.0}

# ---------------------------------------------------------------------------
# 退化族：按「成像链路上的物理机理」而非「表面现象」分组
#
# 这一分组是 I-1 分辨率实验逼出来的修正。原本用 hf_frac 单一变量解释
# DP-SAM 的相对增益，分辨率 / JPEG / 位深降样同样把扰动投在高频
# （hf_frac 0.61–0.99），但增益为负——说明高频位置既非充分也非必要。
# 三族的区别在于**信息是否还留在图里**：
#   additive 加性噪声，仅在观测上叠加扰动，目标的高频细节未被删除
#   tone     光强/对比度映射，是低秩的确定性变换，可逆（除饱和截断）
#   lossy    量化/压缩/降采样，真实删除了高频细节，先验无从恢复
FAMILY = {
    "gaussian_noise": "additive", "salt_pepper": "additive", "stripe_noise": "additive",
    "illumination": "tone", "brightness": "tone", "gamma": "tone", "contrast": "tone",
    "jpeg": "lossy", "bitdepth": "lossy",
    "resolution": "lossy", "resolution_nearest": "lossy",
}

FAMILY_LABEL = {
    "additive": "加性噪声（观测污染，信息未丢失）",
    "tone": "光强/对比度映射（低秩，除饱和外可逆）",
    "lossy": "信息破坏型（量化/压缩/降采样，不可逆）",
}


def _dirs(dataset):
    return {"NEU-Seg": "data/NEU-Seg",
            "Magnetic-Tile": "data/Magnetic-Tile",
            "GC10-DET": "data/GC10-DET"}[dataset]


def _list_images(dataset, n=None, names=None):
    """
    取测试集图像清单。

    划分由代码内种子生成，直接 glob 目录会拿到全量（4170 张）而非测试子集。
    因此优先用**评估记录里的逐图文件名**反查路径 —— 这是唯一能保证
    与 I 系列评估逐图严格对齐的做法。
    """
    root = _dirs(dataset)
    index = {}
    for pat in ("images/*", "img/*", "Images/*", "*/images/*", "*.jpg", "*.png"):
        for f in glob.glob(os.path.join(root, pat)):
            if f.lower().endswith((".jpg", ".png", ".bmp", ".tif")):
                index.setdefault(os.path.basename(f), f)
    if names:
        files = [index[k] for k in sorted(names) if k in index]
        missing = len(names) - len(files)
        print(f"[Info] 由评估记录反查测试集图像：{len(files)}/{len(names)} 张"
              + (f"（{missing} 张未在磁盘上找到）" if missing else ""))
    else:
        files = sorted(index.values())
        print(f"[WARN] 未提供文件清单，使用全量 {len(files)} 张（含训练集，相关分析会失真）")
    if n and len(files) > n:
        idx = np.linspace(0, len(files) - 1, num=n).round().astype(int)
        files = [files[i] for i in sorted(set(idx.tolist()))]
    return files


def _read_gray(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def _corrupt_u8(img_u8, name, level, key):
    """
    按 datasets.__getitem__ 的同一口径施加退化：输入输出都是 float [0,1]，
    apply_corruption 不接受 uint8（早期版本这里传错域，导致照度类算子被整图钳死）。
    """
    f = np.asarray(img_u8, dtype=np.float32) / 255.0
    d = apply_corruption(f, name, level, sample_key=key)
    return np.clip(np.asarray(d, np.float32) * 255.0, 0, 255).round().astype(np.uint8)


# --------------------------------------------------------------- 频带工具
def _radial_profile(img_u8, npix=None):
    """返回 (归一化径向频率中心, 该环内归一化平均功率)。"""
    a = np.asarray(img_u8, dtype=np.float32)
    a = a - a.mean()
    h, w = a.shape
    nb = npix or 64
    F = np.fft.fftshift(np.fft.fft2(a * _window(h, w)))
    P = (F.real ** 2 + F.imag ** 2).ravel()
    prof = np.bincount(_radius_index(h, w, nb), weights=P, minlength=nb)
    tot = prof.sum() + 1e-20
    return np.arange(nb) / float(nb), prof / tot


def band_energies(img_u8):
    """各径向频带的归一化能量占比。"""
    f, prof = _radial_profile(img_u8)
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        out[name] = float(prof[m].sum())
    return out


def high_freq_ratio(img_u8, cutoff=0.30):
    """高频（>cutoff·Nyquist）能量占总能量的比例。"""
    e = band_energies(img_u8)
    hf = e["high"] + e["vhigh"]
    tot = sum(e.values()) + 1e-20
    return hf / tot


def band_snr(clean_u8, deg_u8, npix=64):
    """
    逐频带信噪比：10·log10( 该带信号功率 / 该带噪声功率 )，其中
    「噪声」= 差值图像 (deg − clean) 在该带的功率，「信号」= clean 去均值后
    在该带的功率。

    注意一个物理事实：**纯加性照度偏移不改变交流频谱**。若图像未发生饱和
    截断，差值退化为一个常数（只有 DC），各带噪声功率为 0，SNR 记为 99
    （该带无扰动）。这不是数值缺陷，而是「照度属于 DC/色调层面、不属于
    空间频率层面」的直接体现 —— 正是本文要把照度与噪声区分开的依据。
    """
    c = np.asarray(clean_u8, dtype=np.float32)
    d = np.asarray(deg_u8, dtype=np.float32)
    Pn = _radial_power(d - c, npix)                       # 差值：含 DC
    Ps = _radial_power(c - c.mean(), npix)                # 信号：去均值
    f = np.arange(npix) / float(npix)
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        sig = float(Ps[m].sum())
        noi = float(Pn[m].sum())
        if noi <= 1e-12 * max(1.0, float(Pn.sum())):
            out[name] = 99.0
        elif sig <= 1e-12:
            out[name] = float("nan")
        else:
            out[name] = float(10.0 * np.log10(sig / noi))
    return out


_RADIUS_CACHE = {}
_WINDOW_CACHE = {}


def _radius_index(h, w, npix):
    """
    径向分箱索引，按 (h, w, npix) 缓存。

    大图（GC10-DET 为 1024×500）上 np.indices + sqrt 要分配两份 512K 的
    int64 数组，是整条分析里最贵的一步；而它对同一尺寸的每张图都完全相同，
    因此必须缓存，否则每个算子档位都要重算。
    """
    key = (h, w, npix)
    idx = _RADIUS_CACHE.get(key)
    if idx is None:
        cy, cx = h // 2, w // 2
        yy, xx = np.indices((h, w), dtype=np.float32)
        r = np.sqrt(((yy - cy) / (h / 2.0)) ** 2 + ((xx - cx) / (w / 2.0)) ** 2)
        del yy, xx
        idx = np.clip((r * npix).astype(np.int32), 0, npix - 1).ravel()
        _RADIUS_CACHE[key] = idx
    return idx


def _window(h, w):
    key = (h, w)
    win = _WINDOW_CACHE.get(key)
    if win is None:
        win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        _WINDOW_CACHE[key] = win
    return win


def _radial_power(a, npix=64):
    """数组的径向平均功率谱（不做去均值，DC 保留在 index 0）。"""
    a = np.asarray(a, dtype=np.float32)
    h, w = a.shape
    F = np.fft.fftshift(np.fft.fft2(a * _window(h, w)))
    P = (F.real ** 2 + F.imag ** 2).ravel()
    return np.bincount(_radius_index(h, w, npix), weights=P, minlength=npix)


def perturbation_profile(clean_u8, deg_u8, npix=64):
    """
    扰动谱型：把差值图像 (deg − clean) 的能量按径向频带分解，
    得到「这次退化把能量投到了哪个频带」。

    同时给出 dc_shift（差值均值，单位灰度级），把「色调层面」的
    变化与「空间频率层面」的变化显式分开。
    """
    c = np.asarray(clean_u8, dtype=np.float32)
    d = np.asarray(deg_u8, dtype=np.float32)
    diff = d - c
    Pn = _radial_power(diff, npix)
    tot = float(Pn.sum()) + 1e-20
    f = np.arange(npix) / float(npix)
    frac = {}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        frac[name] = float(Pn[m].sum() / tot)
    return frac, float(diff.mean()), tot


def grad_density(img_u8):
    """梯度幅值均值，作为「边缘密度」的经验代理。"""
    a = np.asarray(img_u8, dtype=np.float32)
    gy = np.diff(a, axis=0, prepend=a[:1])
    gx = np.diff(a, axis=1, prepend=a[:, :1])
    return float(np.sqrt(gx ** 2 + gy ** 2).mean())


# --------------------------------------------------------------- 主流程
def part1_fingerprint(files, levels_per=None, limit=120):
    """每种退化的频带指纹（只需图像，不需模型）。"""
    rows = []
    for name, meta in CORRUPTIONS.items():
        if name in ENHANCEMENTS:               # 补偿类不是退化，不进指纹
            continue
        levels = [l for l in meta["levels"]
                  if _canon(l) != _canon(IDENTITY.get(name, 0))]
        if levels_per:
            levels = levels[:levels_per]
        for lv in levels:
            acc = {b: [] for b in BANDS}
            fr = {b: [] for b in BANDS}
            dc, tot, psnr = [], [], []
            for p in files[:limit]:
                c = _read_gray(p)
                try:
                    d = _corrupt_u8(c, name, lv, os.path.basename(p))
                except Exception:
                    continue
                snr = band_snr(c, d)
                frac, dc_shift, energy = perturbation_profile(c, d)
                for b in BANDS:
                    acc[b].append(snr[b])
                    fr[b].append(frac[b])
                dc.append(dc_shift)
                tot.append(energy)
                psnr.append(_psnr(c, d))
            if not dc:
                continue
            row = {"corruption": name, "level": lv, "n": len(dc),
                   "dc_shift": round(float(np.mean(dc)), 3),
                   "PSNR": round(float(np.mean(psnr)), 2),
                   "perturb_energy": round(float(np.mean(tot)), 1)}
            for b in BANDS:
                row[f"snr_{b}"] = round(float(np.median(acc[b])), 2)
                row[f"frac_{b}"] = round(float(np.mean(fr[b])), 4)
            # 高频投入占比：这次退化有多大比例的能量落在 >0.30 Nyquist
            row["hf_frac"] = round(row["frac_high"] + row["frac_vhigh"], 4)
            # 低频（含 DC）占比 —— 色调类扰动的标志
            row["lf_frac"] = round(row["frac_low"], 4)
            rows.append(row)
    return rows


def _psnr(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse))


def part2_image_stats(files):
    """逐图成像特征（高频占比 / 边缘密度）。"""
    stats = {}
    for p in files:
        c = _read_gray(p)
        stats[os.path.basename(p)] = {
            "hf_ratio": high_freq_ratio(c),
            "grad": grad_density(c),
            "mean": float(c.mean()), "std": float(c.std()),
            "shape": list(c.shape),
        }
    return stats


def _load_recs(root, dataset):
    out = {}
    for f in glob.glob(os.path.join(root, "*", f"{dataset}_*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        out[(d["corruption"], _canon(d["level"]), d["model"])] = d
    return out


def _canon(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() else round(f, 3)
    except Exception:
        return v


def _per_image_map(rec):
    return {r["name"]: r for r in rec.get("per_image", [])}


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 8:
        return float("nan"), float("nan")
    from scipy.stats import spearmanr
    r, p = spearmanr(x, y)
    return float(r), float(p)


def part3_correlation(recs, stats, models, axes=None):
    """逐图：成像特征 vs 性能损失。"""
    axes = axes or ["illumination", "gaussian_noise", "stripe_noise", "salt_pepper"]
    rows = []
    for name in axes:
        for m in models:
            clean = _per_image_map(recs.get(("none", 0, m), {}))
            if not clean:
                continue
            for lv in CORRUPTIONS[name]["levels"]:
                if lv in (0, 0.0):
                    continue
                deg = _per_image_map(recs.get((name, _canon(lv), m), {}))
                if not deg:
                    continue
                xs_hf, xs_gd, ys = [], [], []
                for k, cd in clean.items():
                    if k not in deg or k not in stats:
                        continue
                    xs_hf.append(stats[k]["hf_ratio"])
                    xs_gd.append(stats[k]["grad"])
                    ys.append(cd["Dice"] - deg[k]["Dice"])     # 正 = 性能下降
                r_hf, p_hf = spearman(xs_hf, ys)
                r_gd, p_gd = spearman(xs_gd, ys)
                rows.append({
                    "corruption": name, "level": lv, "model": m, "n": len(ys),
                    "mean_drop_Dice": round(float(np.mean(ys)), 3) if ys else None,
                    "rho_hf": round(r_hf, 4), "p_hf": p_hf,
                    "rho_grad": round(r_gd, 4), "p_grad": p_gd,
                })
    return rows


def part4_axis_regression(recs, models, ref="dpsam",
                          baseline="deeplabv3_r50", fingerprint=None):
    """
    以「算子×档位」为单位：退化的谱型能否预测 DP-SAM 相对基线的增益。

    自变量同时保留三个候选解释：hf_frac（高频投入占比）、dc_shift（色调偏移）、
    PSNR（总体退化量），以便判断增益究竟由「频带位置」还是「退化强度」解释。
    """
    fp = {(r["corruption"], _canon(r["level"])): r for r in (fingerprint or [])}
    out = []
    for (c, lv, m) in list(recs):
        if m != ref or c == "none":
            continue
        ro, rr = recs.get((c, lv, baseline)), recs.get((c, lv, ref))
        rc, rco = recs.get(("none", 0, ref)), recs.get(("none", 0, baseline))
        f = fp.get((c, _canon(lv)))
        if not (ro and rr and rc and rco):
            continue
        out.append({
            "corruption": c, "level": lv,
            "family": FAMILY.get(c, "other"),
            "hf_frac": f.get("hf_frac") if f else None,
            "lf_frac": f.get("lf_frac") if f else None,
            "dc_shift": f.get("dc_shift") if f else None,
            "PSNR": f.get("PSNR") if f else None,
            "delta_clean": round(rc["metrics"]["mIoU"] - rco["metrics"]["mIoU"], 3),
            "delta_deg": round(rr["metrics"]["mIoU"] - ro["metrics"]["mIoU"], 3),
            "gain": round((rr["metrics"]["mIoU"] - ro["metrics"]["mIoU"])
                          - (rc["metrics"]["mIoU"] - rco["metrics"]["mIoU"]), 3),
        })
    summ = {"n_conditions": len(out), "baseline": baseline}
    for key in ("hf_frac", "lf_frac", "dc_shift", "PSNR"):
        xs = [r[key] for r in out if r.get(key) is not None]
        ys = [r["gain"] for r in out if r.get(key) is not None]
        rho, p = spearman(xs, ys)
        summ[f"rho_{key}_vs_gain"] = round(rho, 4)
        summ[f"p_{key}"] = p
        summ[f"n_{key}"] = len(xs)
    return out, summ


# --------------------------------------------------------------- Part 5
def _ols(X, y):
    """
    最小二乘（含截距）。返回系数、标准误、t 值、p 值与 R²。

    不依赖 sklearn：本项目目标环境里没有它。t 检验用
    t = beta / se，自由度 n - k - 1，双侧 p 由 scipy.stats.t 给出。
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, k = X.shape
    if n <= k + 1:
        return None
    A = np.hstack([np.ones((n, 1)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = n - k - 1
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.pinv(A.T @ A)
        se = np.sqrt(np.diag(cov)[1:])
    except Exception:
        se = np.full(k, np.nan)
    t = beta[1:] / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), dof)) if np.all(np.isfinite(t)) else None
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    return {"beta": beta[1:], "se": se, "t": t, "p": p, "r2": r2,
            "n": n, "dof": dof}


def part5_family_model(reg):
    """
    族 vs 高频位置：哪个才是相对增益的真正解释变量？

    三个逐步收紧的检验：
      ① 族间差异      Kruskal–Wallis + 逐族增益均值/正增益占比
      ② 族内相关性    在 additive 族内部，hf_frac 与 PSNR 还能否预测增益
      ③ 增量 R²       gain ~ hf_frac  →  gain ~ hf_frac + 族哑变量，
                      看加入族之后 hf_frac 的偏回归系数是否塌缩

    ③ 是关键：若 hf_frac 的效应在控制族之后显著变小或不再显著，
    则说明「高频位置」这一解释在很大程度上是与族的构成共线的假象。
    """
    rows = [r for r in reg if r.get("family") != "other"]
    out = {"families": [], "within": [], "models": [], "kw": None}

    # ---- ① 族间差异 ----
    groups, labels = [], []
    for fam in ("additive", "tone", "lossy"):
        sub = [r for r in rows if r["family"] == fam]
        if not sub:
            continue
        g = np.array([r["gain"] for r in sub], dtype=float)
        groups.append(g)
        labels.append(fam)
        out["families"].append({
            "family": fam, "label": FAMILY_LABEL[fam], "n": len(sub),
            "mean_gain": round(float(g.mean()), 3),
            "median_gain": round(float(np.median(g)), 3),
            "min_gain": round(float(g.min()), 3),
            "max_gain": round(float(g.max()), 3),
            "share_gain_pos": round(float((g > 0).mean()), 3),
        })
    if len(groups) >= 2:
        H, pv = stats.kruskal(*groups)
        out["kw"] = {"H": round(float(H), 3), "p": float(pv), "groups": labels,
                     "n": int(sum(len(g) for g in groups))}

    # ---- ② 族内相关性 ----
    for fam in labels:
        sub = [r for r in rows if r["family"] == fam]
        for key in ("hf_frac", "PSNR", "dc_shift"):
            xs = [r[key] for r in sub if r.get(key) is not None]
            ys = [r["gain"] for r in sub if r.get(key) is not None]
            if len(xs) < 4 or len(set(np.round(xs, 6))) < 3:
                continue                       # 族内该变量近似常数，无法排序
            rho, p = spearman(xs, ys)
            out["within"].append({"family": fam, "predictor": key, "n": len(xs),
                                  "rho": round(rho, 4), "p": p})

    # ---- ④ 族间相关系数之差（Fisher z）----
    # ②③ 只给出「各族内 gain~PSNR 的点估计符号不同」。要断言「符号翻转」
    # 必须检验两个相关系数本身是否显著不等，否则只是两组点估计的描述。
    # 做法：Fisher z 变换后作两独立样本 z 检验。
    def _corr_of(fam, key):
        sub = [r for r in rows if r["family"] == fam
               and r.get(key) is not None]
        if len(sub) < 4:
            return None
        xs = [r[key] for r in sub]
        ys = [r["gain"] for r in sub]
        if len(set(np.round(xs, 6))) < 3:
            return None
        rho, p = spearman(xs, ys)
        return {"rho": rho, "p": p, "n": len(sub)}

    def _fisher_z(rho, n):
        # n<=3 时相关系数无定义，调用方已保证 n>=4
        z = 0.5 * np.log((1.0 + rho) / (1.0 - rho))
        return z, 1.0 / np.sqrt(n - 3.0)      # (z, 标准误)

    base = _corr_of("additive", "PSNR")
    if base:
        for fam in ("tone", "lossy"):
            o = _corr_of(fam, "PSNR")
            if not o:
                continue
            z1, se1 = _fisher_z(base["rho"], base["n"])
            z2, se2 = _fisher_z(o["rho"], o["n"])
            se = np.sqrt(se1 ** 2 + se2 ** 2)
            zstat = (z1 - z2) / se if se > 0 else 0.0
            p = 2.0 * (1.0 - stats.norm.cdf(abs(zstat)))
            out["within"].append({
                "family": f"additive vs {fam}", "predictor": "PSNR(ρ之差)",
                "n": f"{base['n']}+{o['n']}",
                "rho": round(float(base["rho"] - o["rho"]), 4),
                "p": float(p)})

    # ---- ③ 增量 R² ----
    use = [r for r in rows if r.get("hf_frac") is not None]
    if len(use) >= 8:
        y = np.array([r["gain"] for r in use], dtype=float)
        hf = np.array([r["hf_frac"] for r in use], dtype=float)
        d_tone = np.array([1.0 if r["family"] == "tone" else 0.0 for r in use])
        d_lossy = np.array([1.0 if r["family"] == "lossy" else 0.0 for r in use])

        m1 = _ols(hf.reshape(-1, 1), y)
        m2 = _ols(np.column_stack([hf, d_tone, d_lossy]), y)
        if m1 and m2:
            out["models"] = [{
                "model": "gain ~ hf_frac", "n": m1["n"],
                "r2": round(m1["r2"], 4),
                "beta_hf": round(float(m1["beta"][0]), 3),
                "t_hf": round(float(m1["t"][0]), 3),
                "p_hf": float(m1["p"][0]),
            }, {
                "model": "gain ~ hf_frac + family", "n": m2["n"],
                "r2": round(m2["r2"], 4),
                "beta_hf": round(float(m2["beta"][0]), 3),
                "t_hf": round(float(m2["t"][0]), 3),
                "p_hf": float(m2["p"][0]),
            }]
            out["delta_r2"] = round(m2["r2"] - m1["r2"], 4)
    return out


# --------------------------------------------------------------- 输出
def _csv(rows, path):
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] {path} ({len(rows)} 行)")


def _md(rows, cols):
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    ls = [head, sep]
    for r in rows:
        ls.append("| " + " | ".join("—" if r.get(c) is None else str(r.get(c))
                                    for c in cols) + " |")
    return "\n".join(ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="NEU-Seg")
    ap.add_argument("--rec-root", default="outputs/paper/I")
    ap.add_argument("--n", type=int, default=840)
    ap.add_argument("--limit-fp", type=int, default=120)
    ap.add_argument("--out-dir", default="outputs/paper/spectrum")
    ap.add_argument("--fig-dir", default="outputs/paper/figures")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    ds = args.dataset

    # 先读记录：测试集逐图文件名以它为准
    recs = _load_recs(args.rec_root, ds)
    print(f"[Info] 载入 {len(recs)} 条评估记录")
    test_names = set()
    for k, r in recs.items():
        if k[0] == "none":
            test_names |= {x["name"] for x in r.get("per_image", [])}
    if not test_names:
        # 退一步：任取一个条件
        for k, r in recs.items():
            test_names |= {x["name"] for x in r.get("per_image", [])}
        print("[WARN] 未找到 clean 记录，改用其他条件的逐图清单")
    print(f"[Info] 测试集逐图文件名 {len(test_names)} 个")

    files = _list_images(ds, args.n, names=test_names)
    print(f"[Info] {ds}：{len(files)} 张测试图像用于频域分析")

    # ---- 1 退化指纹 ----
    fp = part1_fingerprint(files, limit=args.limit_fp)
    _csv(fp, os.path.join(args.out_dir, f"{ds}_1_degradation_fingerprint.csv"))

    # ---- 2 逐图成像特征 ----
    stats = part2_image_stats(files)
    print(f"[OK] 逐图成像特征 {len(stats)} 张"
          f"（HF 占比 中位 {np.median([v['hf_ratio'] for v in stats.values()]):.3f}）")

    # ---- 3 特征–损失相关 ----
    models = ["dpsam", "deeplabv3_r50", "unet"]
    corr = part3_correlation(recs, stats, [m for m in models
                                           if any(k[2] == m for k in recs)])
    _csv(corr, os.path.join(args.out_dir, f"{ds}_3_feature_correlation.csv"))

    # ---- 4 频带指纹 vs 相对增益 ----
    reg, summ = part4_axis_regression(recs,
                                      [m for m in models if any(k[2] == m for k in recs)],
                                      fingerprint=fp)
    _csv(reg, os.path.join(args.out_dir, f"{ds}_4_fingerprint_vs_gain.csv"))

    # ---- 5 族内 / 族间：高频位置 vs 退化机理 ----
    fam = part5_family_model(reg)
    _csv(fam["families"], os.path.join(args.out_dir, f"{ds}_5_family_summary.csv"))
    _csv(fam["within"], os.path.join(args.out_dir, f"{ds}_5_within_family_corr.csv"))
    if fam["models"]:
        _csv(fam["models"], os.path.join(args.out_dir, f"{ds}_5_nested_ols.csv"))

    # ---- 图：退化指纹散点 ----
    _plot_fingerprint(fp, os.path.join(args.fig_dir, f"{ds}_degradation_fingerprint.png"))
    _plot_hf_gain(reg, os.path.join(args.fig_dir, f"{ds}_hf_bias_vs_gain.png"))

    # ---- 简报 ----
    rho_lines = []
    for m in sorted({r["model"] for r in corr}):
        sub = [r for r in corr if r["model"] == m]
        sig = [r for r in sub if r["p_hf"] is not None and r["p_hf"] < 0.05]
        pos = sum(1 for r in sig if r["rho_hf"] > 0)
        rho_lines.append({
            "model": m, "n_conditions": len(sub),
            "n_sig_p05": len(sig),
            "n_positive_when_sig": pos,
            "mean_rho_hf": round(float(np.mean([r["rho_hf"] for r in sub
                                                if np.isfinite(r["rho_hf"])])), 4),
            "max_rho_hf": round(float(np.nanmax([r["rho_hf"] for r in sub])), 4),
        })

    lines = [
        f"# I-7 频域分析 — {ds}", "",
        f"图像 {len(files)} 张（测试划分，由评估记录反查对齐）；评估记录 {len(recs)} 条。",
        "径向频带定义（归一化频率）：low 0–0.10、mid 0.10–0.30、"
        "high 0.30–0.60、vhigh 0.60–1.00。",
        "",
        "## 1 退化指纹", "",
        "`frac_*` = 差值图像 (退化 − 干净) 的能量在各频带的占比，"
        "`hf_frac` = frac_high + frac_vhigh（扰动有多少落在高频），"
        "`dc_shift` = 差值的灰度均值（色调层面的整体偏移）。", "",
        "> 关键含义：**纯加性照度偏移不改变交流频谱**（不饱和时 `snr_high` 取 99，"
        "表示该带未被扰动），它属于 DC/色调层面；而噪声类退化几乎全部落在高频。"
        "这两类不能用同一个「退化强度」指标混为一谈。", "",
        _md(sorted(fp, key=lambda r: -r.get("hf_frac", -99)),
            ["corruption", "level", "n", "dc_shift", "PSNR", "lf_frac",
             "frac_mid", "hf_frac", "snr_low", "snr_mid", "snr_high", "snr_vhigh"]),
        "",
        "## 3 逐图高频占比 vs 性能损失（Spearman）", "",
        "H3 的**图像侧**版本：若「图像本身高频内容多」是失效主因，"
        "则 `rho_hf` 应显著为正。", "",
        _md(corr, ["corruption", "level", "model", "n", "mean_drop_Dice",
                   "rho_hf", "p_hf", "rho_grad", "p_grad"]),
        "",
        "### 分模型汇总", "",
        _md(rho_lines, ["model", "n_conditions", "n_sig_p05",
                        "n_positive_when_sig", "mean_rho_hf", "max_rho_hf"]),
        "",
        "## 4 退化谱型 vs DP-SAM 相对增益", "",
        f"条件数 {summ['n_conditions']}。以四个候选解释量分别对 `gain` 做 Spearman：", "",
        _md([{"explanatory": k,
              "rho": summ.get(f"rho_{k}_vs_gain"),
              "p": summ.get(f"p_{k}"),
              "n": summ.get(f"n_{k}")}
             for k in ("hf_frac", "lf_frac", "dc_shift", "PSNR")],
            ["explanatory", "rho", "p", "n"]),
        "",
        "> `gain` = (DP-SAM − DeepLabV3-R50) 在退化条件下的差值 − 干净条件下的差值；"
        "正表示退化让 DP-SAM 的相对位置改善。",
        "",
        _md(reg, ["corruption", "level", "family", "hf_frac", "dc_shift", "PSNR",
                  "delta_clean", "delta_deg", "gain"]),
        "",
        "## 5 真正解释量：退化机理 vs 频谱位置", "",
        "第 4 节把全部条件混在一起做相关，会混入**族的构成共线**——"
        "分辨率/JPEG/位深降样的扰动同样落在高频，却让 DP-SAM 更吃亏。"
        "这里按成像链路上的物理机理分三组，再检验「高频位置」是否还有独立解释力。", "",
        "| 族 | 含义 | n | 增益均值 | 增益中位 | 最小 | 最大 | gain>0 占比 |",
        "|---|---|---|---|---|---|---|---|",
    ] + [
        f"| {r['family']} | {r['label']} | {r['n']} | {r['mean_gain']} | "
        f"{r['median_gain']} | {r['min_gain']} | {r['max_gain']} | "
        f"{r['share_gain_pos']} |" for r in fam["families"]
    ] + [
        "",
        (f"族间差异 Kruskal–Wallis：H = {fam['kw']['H']}，p = "
         f"{fam['kw']['p']:.3e}，df = {len(fam['kw']['groups']) - 1}。"
         if fam.get("kw") else "（族不足，未做 Kruskal–Wallis）"),
        "",
        "**族内相关**（在机理相同的前提下，频谱位置/强度还能否解释增益）：", "",
        _md(fam["within"], ["family", "predictor", "n", "rho", "p"]),
        "",
        "**嵌套 OLS**（看 `hf_frac` 的效应是否被族哑变量吸收）：", "",
        _md(fam["models"], ["model", "n", "r2", "beta_hf", "t_hf", "p_hf"]),
        "",
        (f"加入族哑变量后 ΔR² = {fam['delta_r2']}。"
         if fam.get("models") else ""),
        "",
    ]
    md = os.path.join(args.out_dir, f"{ds}_I7_spectrum_report.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] {md}")

    print("\n【退化指纹摘要（hf_frac 降序 = 越伤高频）】")
    for r in sorted(fp, key=lambda r: -(r.get("hf_frac") or -99))[:12]:
        print(f"  {r['corruption']:16s} {str(r['level']):>7s}  "
              f"dc {r['dc_shift']:>8}  lf {r['lf_frac']:>6}  hf {r['hf_frac']:>6}  "
              f"PSNR {r['PSNR']:>6}")
    print("\n  低 hf_frac（色调型）:")
    for r in sorted(fp, key=lambda r: (r.get("hf_frac") if r.get("hf_frac") is not None else 9))[:6]:
        print(f"  {r['corruption']:16s} {str(r['level']):>7s}  "
              f"dc {r['dc_shift']:>8}  lf {r['lf_frac']:>6}  hf {r['hf_frac']:>6}  "
              f"PSNR {r['PSNR']:>6}")
    print("\n【高频占比 vs 损失（rho, 显著项占比）】")
    for r in rho_lines:
        print(f"  {r['model']:16s} 条件 {r['n_conditions']:3d}  "
              f"显著 {r['n_sig_p05']:3d}（其中正相关 {r['n_positive_when_sig']}）  "
              f"平均 rho {r['mean_rho_hf']:+.4f}")
    print("\n【谱型 → 增益 的四个候选解释量】")
    for k in ("hf_frac", "lf_frac", "dc_shift", "PSNR"):
        print(f"  {k:10s} rho={summ.get(f'rho_{k}_vs_gain')!s:>8s}  "
              f"p={summ.get(f'p_{k}'):.3g}  n={summ.get(f'n_{k}')}")


def _plot_fingerprint(fp, out):
    """每个算子族取最重一档，画频带能量占比的堆叠条形图。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not fp:
        return
    fams = sorted({r["corruption"] for r in fp})
    order = ["low", "mid", "high", "vhigh"]
    colors = ["#8c8c8c", "#4c9be8", "#f0a03c", "#c0392b"]
    labels, mat = [], []
    for fam in fams:
        sub = [r for r in fp if r["corruption"] == fam]
        if not sub:
            continue
        # 「最重一档」用 PSNR 最低者代表
        worst = min(sub, key=lambda r: (r.get("PSNR") if r.get("PSNR") is not None else 99))
        vals = [worst.get(f"frac_{b}") or 0.0 for b in order]
        s = sum(vals) or 1.0
        labels.append(f"{fam}\n({worst['level']})")
        mat.append([v / s for v in vals])
    if not mat:
        return
    mat = np.array(mat)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    left = np.zeros(len(mat))
    for i, b in enumerate(order):
        ax.barh(range(len(mat)), mat[:, i], left=left, color=colors[i],
                label=f"{b} ({BANDS[b][0]}–{BANDS[b][1]})", height=0.68)
        left += mat[:, i]
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Fraction of perturbation energy", fontsize=9)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.5, ncol=4, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, -0.30))
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def _plot_hf_gain(reg, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    pts = [r for r in reg if r.get("hf_frac") is not None]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    fams = sorted({r["corruption"] for r in pts})
    cmap = plt.get_cmap("tab10")
    for i, fam in enumerate(fams):
        sub = [r for r in pts if r["corruption"] == fam]
        ax.scatter([r["hf_frac"] for r in sub], [r["gain"] for r in sub],
                   s=28, color=cmap(i % 10), label=fam, alpha=0.9)
    ax.axhline(0, color="grey", lw=1, ls=":")
    ax.set_xlabel("High-frequency share of the perturbation", fontsize=9)
    ax.set_ylabel("DP-SAM relative gain over DeepLabV3-R50 (mIoU pts)", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
