# -*- coding: utf-8 -*-
"""
P-2a 通道级机制诊断：照度退化究竟破坏了 InputAdapter 的哪一个通道
=============================================================================
问题
-----------------------------------------------------------------------------
I-8 已测出「暗端饱和截断」只能解释 DP-SAM 超额损失的约 20%。
剩下的 80% 从哪来？本脚本从**通道**这一层去定位，而不是继续做黑箱回归。

为什么必须先看通道
-----------------------------------------------------------------------------
InputAdapter 的构造是

    g   = min-max(I)                 逐样本归一化到 [0,1]
    ch0 = g
    ch1 = CLAHE(g)                   CLAHE 内部**又做了一次 min-max**
    ch2 = Scharr(g) / max            梯度幅值同样逐样本归一化

对**加性**照度漂移 I → clip(I + δ·255, 0, 255)：

  · 若没有任何像素落到饱和区，min-max 把加性偏移**完全抵消**，
    ch0/ch1/ch2 三个通道与干净图逐像素相同 → 模型应当毫无损失；
  · 一旦有像素落到 0（欠曝光）或 255（过曝光），这些像素的信息**不可逆丢失**，
    且它们在空间上聚成连通块（因为原图暗部本来就是连成片的）。

于是「损失全部来自截断」是零假设。但 I-8 说截断解释不了大部分超额损失，
所以一定还有第二个机制。候选有两个，且**都是 DP-SAM 独有**
（CNN 基线没有 CLAHE 通道、也没有梯度先验通道）：

  H-C  CLAHE 在塌陷区放大噪声：塌陷 tile 的直方图挤在单个 bin，
       CDF 在此处极陡，任何残存噪声被放大成块状伪影；
  H-G  Scharr 在塌陷区**边界**产生虚假边缘：塌陷区内部平坦、邻接区有纹理，
       两者交界是一条人为阶跃，梯度通道会把这条轮廓当成真实边缘注入解码器
       （cfg.decoder.use_edge_prior=True，该通道确实被送到解码器）。

本脚本把这两个假设变成可测量的数，再交给 P-2a 的模型侧消融去验证因果。

指标（每张图、每个 δ）
-----------------------------------------------------------------------------
  clip_frac        退化图落到饱和端（0 或 255）的像素比例
  collapse_frac    真正「塌陷」的像素比例（原图 + δ 越界的部分）
  n_levels         退化后的有效灰阶数（信息量代理）
  mae_g            min-max 后灰度通道与干净图的平均绝对误差（不可逆损失的 totality）
  mae_c1 / mae_c2  CLAHE / Scharr 通道与干净图的平均绝对误差
  std_c1_in        塌陷区**内部** CLAHE 输出的标准差（H-C：应被放大）
  std_c1_out       非塌陷区 CLAHE 输出的标准差（作为基线）
  grad_edge_ratio  Scharr 在塌陷边界带的均值 / 全局均值（H-G：应 > 1）
  grad_in_ratio    塌陷区内部 Scharr 均值 / 全局均值（H-G 的反面：应 < 1）

Usage:
    python tools/analyze_illum_channels.py --n 200 --device cuda
    python tools/analyze_illum_channels.py --deltas -0.30 -0.15 0.30 --n 60
"""

import argparse
import csv
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import torch.nn.functional as F                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from _common import make_config                               # noqa: E402
from dpsam.data.corruptions import apply_corruption           # noqa: E402
from dpsam.data.datasets import build_dataset                 # noqa: E402
from dpsam.data.preprocess import imread                      # noqa: E402
from dpsam.models.clahe import CLAHE, ScharrGradient          # noqa: E402


def minmax(x):
    """逐样本 min-max 归一化，与 InputAdapter.forward 完全一致。"""
    lo = x.amin(dim=(1, 2, 3), keepdim=True)
    hi = x.amax(dim=(1, 2, 3), keepdim=True)
    return ((x - lo) / (hi - lo + 1e-8)).clamp(0, 1)


# ---------------------------------------------------------------------------
# 归一化锚点敏感性
# ---------------------------------------------------------------------------
# min-max 的锚点是图像的**极值**，而照度退化的 saturating clip 恰好作用在同一个
# 位置上：欠曝光把 min 顶到 0，过曝光把 max 顶到 255。于是归一化区间本身被退化
# 改写，非饱和像素的**相对**灰度随之整体偏移——即使这些像素一个比特都没丢。
#
# 若换用对饱和鲁棒的分位数 / 矩估计做锚点，同样的退化造成的扭曲应当显著变小。
# 这一组对照直接决定 P-2b 能不能用「换归一化」这条免训练的路子去修照度短板。
def _quantile(x, q):
    """逐样本分位数；x 为 [B,1,H,W]。"""
    flat = x.flatten(1)
    k = int(round(q * (flat.shape[1] - 1)))
    return flat.kthvalue(k + 1, dim=1, keepdim=True).values.view(x.shape[0], 1, 1, 1)


NORM_SCHEMES = ("minmax", "p1p99", "p5p95", "meanstd", "medmad")


def normalize(x, scheme):
    """x: [B,1,H,W] 任意值域 → [0,1]。"""
    if scheme == "minmax":
        lo = x.amin(dim=(1, 2, 3), keepdim=True)
        hi = x.amax(dim=(1, 2, 3), keepdim=True)
    elif scheme == "p1p99":
        lo, hi = _quantile(x, 0.01), _quantile(x, 0.99)
    elif scheme == "p5p95":
        lo, hi = _quantile(x, 0.05), _quantile(x, 0.95)
    elif scheme == "meanstd":
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        sd = x.std(dim=(1, 2, 3), keepdim=True) + 1e-8
        lo, hi = mu - 3.0 * sd, mu + 3.0 * sd
    elif scheme == "medmad":
        med = x.flatten(1).median(dim=1, keepdim=True).values.view(x.shape[0], 1, 1, 1)
        mad = (x - med).abs().flatten(1).median(dim=1, keepdim=True).values
        mad = mad.view(x.shape[0], 1, 1, 1) + 1e-8
        lo, hi = med - 3.0 * 1.4826 * mad, med + 3.0 * 1.4826 * mad
    else:
        raise ValueError(scheme)
    return ((x - lo) / (hi - lo + 1e-8)).clamp(0, 1)


def build_channels(g, clahe, grad):
    """g 已归一化到 [0,1]；返回 (ch0, ch1, ch2)。"""
    return g, clahe(g), grad(g)


def to_mask(m, ref):
    """把任意形状的掩码对齐到 ref 的 [1,1,H,W] 并转为布尔。"""
    while m.dim() < ref.dim():
        m = m.unsqueeze(1)
    return (m.expand_as(ref) > 0.5)


def analyze_one(img01, deg01, clahe, grad, device, delta):
    """img01 / deg01 均为 [1,1,H,W] 的 [0,1] 张量（退化已在原始分辨率施加）。"""
    res = {}
    img01 = img01.to(device)
    deg01 = deg01.to(device)
    g_c = minmax(img01)
    g_d = minmax(deg01)
    _, c1_c, c2_c = build_channels(g_c, clahe, grad)
    _, c1_d, c2_d = build_channels(g_d, clahe, grad)

    # ---- 饱和与塌陷 ----
    eps = 0.5 / 255.0
    if delta < 0:
        clip = (deg01 <= eps).float()
        # 塌陷 = 原图亮度不足以承受该负偏移
        collapse = ((img01 + delta) <= 0).float()
    else:
        clip = (deg01 >= 1.0 - eps).float()
        collapse = ((img01 + delta) >= 1.0).float()
    res["clip_frac"] = float(clip.mean())
    res["collapse_frac"] = float(collapse.mean())
    res["n_levels"] = int(torch.unique(torch.round(deg01 * 255)).numel())

    # ---- 归一化锚点敏感性 ----
    # 对同一张退化图，改用不同的归一化锚点，看「与干净图的偏差」能压掉多少。
    # mae_*_all 含塌陷像素（那部分不可恢复，任何方案都压不掉）；
    # mae_*_keep 只在非塌陷区上算，反映纯粹的**锚点扭曲**。
    keep = (collapse < 0.5)
    for scheme in NORM_SCHEMES:
        d_abs = (normalize(deg01, scheme) - normalize(img01, scheme)).abs()
        km = to_mask(keep, d_abs)
        res[f"mae_{scheme}_all"] = float(d_abs.mean())
        res[f"mae_{scheme}_keep"] = (float(d_abs[km].mean())
                                     if int(km.sum()) >= 32 else float("nan"))

    # ---- 各通道与干净图的偏差（现役 min-max 口径下）----
    res["mae_g"] = float((g_d - g_c).abs().mean())
    res["mae_c1"] = float((c1_d - c1_c).abs().mean())
    res["mae_c2"] = float((c2_d - c2_c).abs().mean())

    def masked_std(x, m):
        mb = to_mask(m, x)
        return float(x[mb].std()) if int(mb.sum()) >= 32 else float("nan")

    # ---- H-C：CLAHE 在塌陷区内部的标准差（噪声放大）----
    res["std_c1_in"] = masked_std(c1_d, collapse)
    res["std_c1_out"] = masked_std(c1_d, 1.0 - collapse)
    res["std_c0_in"] = masked_std(g_d, collapse)

    # ---- H-G：Scharr 在塌陷边界带的响应（虚假边缘）----
    dil = F.max_pool2d(collapse, kernel_size=5, stride=1, padding=2)
    band_b = to_mask((dil - collapse).clamp(0, 1), c2_d)
    cm_b = to_mask(collapse, c2_d)
    gmean = float(c2_d.mean())
    res["grad_edge_ratio"] = (float(c2_d[band_b].mean() / gmean)
                              if int(band_b.sum()) >= 32 and gmean > 1e-8
                              else float("nan"))
    res["grad_in_ratio"] = (float(c2_d[cm_b].mean() / gmean)
                            if int(cm_b.sum()) >= 32 and gmean > 1e-8
                            else float("nan"))
    # 同一位置在**干净**图上的比值——塌陷区不是随机位置，它天然落在原图极值处，
    # 那里本来就有真实边缘。只有退化值与干净值之差才对应「新引入的虚假边缘」。
    gm_c = float(c2_c.mean())
    res["grad_edge_ratio_clean"] = (float(c2_c[band_b].mean() / gm_c)
                                    if int(band_b.sum()) >= 32 and gm_c > 1e-8
                                    else float("nan"))
    return res


def main():
    p = argparse.ArgumentParser("P-2a 照度通道机制诊断")
    p.add_argument("--dataset", type=str, default="NEU-Seg")
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--deltas", type=float, nargs="+",
                   default=[-0.45, -0.30, -0.15, 0.15, 0.30, 0.45])
    p.add_argument("--n", type=int, default=200, help="抽样图数；0 表示全量")
    p.add_argument("--stride", type=int, default=0,
                   help="抽样步长；0 表示按 --n 均匀取")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str,
                   default="outputs/paper/P2_illum_mechanism")
    args = p.parse_args()

    cfg = make_config(argparse.Namespace(
        dataset=args.dataset, data_root=args.data_root, image_size=args.image_size,
        num_classes=0, sam_ckpt="", device=args.device, seed=42, ckpt="",
        output="outputs", num_workers=0, lite=False), {})
    ds = build_dataset(cfg, args.split)
    paths = [s[0] for s in ds.samples]
    if args.stride > 0:
        paths = paths[::args.stride]
    elif args.n > 0 and args.n < len(paths):
        idx = np.linspace(0, len(paths) - 1, args.n).astype(int)
        paths = [paths[i] for i in idx]

    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    clahe = CLAHE(clip_limit=cfg.input_adapter.clahe_clip,
                  tile_grid_size=cfg.input_adapter.clahe_tile).to(dev).eval()
    grad = ScharrGradient().to(dev).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for di, delta in enumerate(args.deltas):
        agg = {}
        for fp in paths:
            name = os.path.basename(fp)
            img = imread(fp, grayscale=True)          # [H,W] ∈ [0,1]
            deg = apply_corruption(img, "illumination", delta, sample_key=name)
            it = torch.from_numpy(np.asarray(img, dtype=np.float32))[None, None]
            dt = torch.from_numpy(np.asarray(deg, dtype=np.float32))[None, None]
            r = analyze_one(it, dt, clahe, grad, dev, delta)
            r["name"] = name
            r["delta"] = delta
            rows.append(r)
            for k, v in r.items():
                if k in ("name", "delta"):
                    continue
                agg.setdefault(k, []).append(v)
        summary = {k: (float(np.nanmean(v)) if v else float("nan"))
                   for k, v in agg.items()}
        summary["delta"] = delta
        summary["n"] = len(paths)
        print(f"\n=== δ = {delta:+.2f}  (n={len(paths)}) ===")
        print(f"  塌陷占比 {summary['collapse_frac']*100:.1f}%  "
              f"饱和占比 {summary['clip_frac']*100:.1f}%  "
              f"有效灰阶 {summary['n_levels']:.0f}")
        print("  --- 归一化锚点敏感性（与干净图的 MAE，越小越鲁棒）---")
        base = summary["mae_minmax_all"]
        for scheme in NORM_SCHEMES:
            a, k = summary[f"mae_{scheme}_all"], summary[f"mae_{scheme}_keep"]
            tag = "  ← 现状" if scheme == "minmax" else ""
            print(f"    {scheme:8s}  全图 {a:.4f} (×{a/base:.2f})   "
                  f"非塌陷区 {k:.4f}{tag}")
        print("  --- 通道与假设检验 ---")
        for k in ["mae_g", "mae_c1", "mae_c2", "std_c0_in", "std_c1_in",
                  "std_c1_out", "grad_edge_ratio", "grad_edge_ratio_clean",
                  "grad_in_ratio"]:
            print(f"    {k:22s} = {summary[k]:.4f}")

    # 落盘
    csv_path = os.path.join(args.out_dir, "channel_stats.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 汇总
    by_delta = {}
    for delta in args.deltas:
        rs = [r for r in rows if r["delta"] == delta]
        by_delta[str(delta)] = {
            k: float(np.nanmean([r[k] for r in rs]))
            for k in rs[0] if k not in ("name", "delta")
        }
    summ_path = os.path.join(args.out_dir, "channel_summary.json")
    with open(summ_path, "w", encoding="utf-8") as f:
        json.dump({"n_images": len(paths), "split": args.split,
                   "dataset": args.dataset, "image_size": args.image_size,
                   "by_delta": by_delta}, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] 逐图 → {csv_path}\n[Done] 汇总 → {summ_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
