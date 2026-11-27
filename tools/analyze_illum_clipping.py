"""
I-8 暗端饱和截断机制验证（免训练，CPU）

背景
----
阶段 1 的照度轴暴露一个方向不对称：DP-SAM 在**欠曝光**方向的损失远大于过曝光
（δ=−0.30 掉 12.54 mIoU，δ=+0.30 只掉 1.52）。一个自然的物理解释是：工业图像
多为中高灰度，变暗会把本已偏暗的缺陷像素推向 0 而被**截断**，信息不可逆丢失；
变亮则不易触顶。

本脚本把该解释从推测变为可检验的命题：

    H: 单张图被暗端截断的像素比例越高，DP-SAM 相对基线的**超额**损失越大。

之所以用「相对基线的超额损失」而不是 DP-SAM 的绝对损失：基线同样受截断影响，
只有扣除基线之后的残差才对应「DP-SAM 特有的脆弱性」。

输出
----
  <out>/<ds>_8_clipping_mechanism.csv   逐图：截断比例 + 各模型下降
  <out>/<ds>_8_clipping_report.md       相关检验与分组中位数
"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse                                              # noqa: E402
import json                                                  # noqa: E402

import numpy as np                                           # noqa: E402
import cv2                                                   # noqa: E402
from scipy import stats                                      # noqa: E402

from analyze_spectrum import _list_images                    # noqa: E402

# 被截断的判定：像素灰度 + 255·δ < 0，即 gray < −255·δ（δ<0）
CLIP_EPS = 0.0


def per_image(rec_dir, dataset, model, condition):
    p = os.path.join(rec_dir, condition, f"{dataset}_{model}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    return {r["name"]: r for r in d.get("per_image", [])}


def clip_fraction(gray, delta):
    """施加 δ 后落到 0 以下的像素比例。"""
    thr = -255.0 * delta                      # delta<0 时为正阈值
    if thr <= CLIP_EPS:
        return 0.0, 0.0
    below = float((gray < thr).mean())
    # 实际被截断掉的灰度总量（归一化为「平均损失多少灰阶」），兼顾「有多少像素」
    # 与「损失多深」两个侧面
    depth = float(np.maximum(thr - gray, 0.0).mean()) / 255.0
    return below, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="NEU-Seg")
    ap.add_argument("--rec-root", default="outputs/paper/I")
    ap.add_argument("--out-dir", default="outputs/paper/spectrum")
    ap.add_argument("--models", default="dpsam,deeplabv3_r50,unet,fcn_r50,"
                                       "segformer_b0,deeplabv3_mbv3,lraspp_mbv3")
    ap.add_argument("--deltas", default="-0.15,-0.30,-0.45")
    ap.add_argument("--n", type=int, default=840)
    args = ap.parse_args()

    ds = args.dataset
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    deltas = [float(x) for x in args.deltas.split(",") if x.strip()]

    # ---- 干净基线逐图 ----
    clean = {m: per_image(args.rec_root, ds, m, "clean_0") for m in models}
    clean = {m: v for m, v in clean.items() if v}
    if "dpsam" not in clean or "deeplabv3_r50" not in clean:
        print("[FAIL] 缺少 dpsam / deeplabv3_r50 的干净基线逐图记录")
        return 1

    names = sorted(clean["dpsam"].keys())
    files = _list_images(ds, args.n, names=names)
    by_name = {os.path.basename(f): f for f in files}
    print(f"[OK] 测试图 {len(names)} 张，定位到 {len(by_name)} 个文件")

    rows, summary = [], []
    for delta in deltas:
        cond = f"illumination_{delta:g}"
        deg = {m: per_image(args.rec_root, ds, m, cond) for m in clean}
        deg = {m: v for m, v in deg.items() if v}
        if "dpsam" not in deg:
            print(f"[SKIP] {cond} 无记录")
            continue

        xs_below, xs_depth, ys_excess = [], [], []
        per_model_drop = {m: [] for m in deg}
        rows_abs_d, rows_abs_b = [], []
        for nm in names:
            f = by_name.get(nm)
            if not f:
                continue
            g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            g = g.astype(np.float32)
            below, depth = clip_fraction(g, delta)

            c_d = clean["dpsam"][nm]["mIoU"]
            d_d = deg["dpsam"][nm]["mIoU"]
            c_b = clean["deeplabv3_r50"][nm]["mIoU"]
            d_b = deg["deeplabv3_r50"][nm]["mIoU"]
            excess = (d_d - c_d) - (d_b - c_b)     # 负值 = DP-SAM 超额损失
            xs_below.append(below)
            xs_depth.append(depth)
            ys_excess.append(excess)
            for m in deg:
                if nm in deg[m] and nm in clean[m]:
                    per_model_drop[m].append(deg[m][nm]["mIoU"] - clean[m][nm]["mIoU"])
            rows_abs_d.append(d_d)
            rows_abs_b.append(d_b)
            rows.append({"dataset": ds, "delta": delta, "name": nm,
                         "clip_frac": round(below, 5),
                         "clip_depth": round(depth, 5),
                         "excess_drop_dpsam": round(excess, 3),
                         # 绝对精度用于识别「地板效应」：若强截断组的绝对 mIoU
                         # 已接近 0，则超额损失趋 0 只是被压平，不能读作
                         # 「DP-SAM 反而在强截断图上更好」。
                         "dpsam_deg": round(d_d, 3),
                         "base_deg": round(d_b, 3)})

        if len(xs_below) < 30:
            continue
        for key, xs in (("clip_frac", xs_below), ("clip_depth", xs_depth)):
            if len(set(np.round(xs, 6))) < 3:
                continue
            rho, p = stats.spearmanr(xs, ys_excess)
            summary.append({"delta": delta, "predictor": key, "n": len(xs),
                            "rho": round(float(rho), 4), "p": float(p)})
        # 按截断比例三分位分组看超额损失的中位数
        q = np.quantile(xs_below, [0.0, 1 / 3, 2 / 3, 1.0])
        for i in range(3):
            # 半开区间 [q_i, q_{i+1})，末组闭区间，避免边界值被重复计入两组
            if i < 2:
                idx = [j for j, x in enumerate(xs_below)
                       if q[i] <= x < q[i + 1]]
            else:
                idx = [j for j, x in enumerate(xs_below) if q[i] <= x <= q[i + 1]]
            sel = [ys_excess[j] for j in idx]
            sel_d = [rows_abs_d[j] for j in idx]
            sel_b = [rows_abs_b[j] for j in idx]
            if len(sel) < 10:
                continue      # 组太小（如 δ=−0.15 时下三分位为空）不足以下结论
            summary.append({"delta": delta,
                            "predictor": f"clip_frac 三分位{i + 1}",
                            "n": len(sel),
                            "rho": round(float(np.median(sel)), 4),
                            "p": ""})
            summary.append({"delta": delta,
                            "predictor": f"　└ 该组绝对 mIoU(DP-SAM/基线)",
                            "n": len(sel),
                            "rho": f"{np.median(sel_d):.1f}/{np.median(sel_b):.1f}",
                            "p": ""})
        print(f"  δ={delta}: 截断比例中位 {np.median(xs_below):.3f}  "
              f"超额损失中位 {np.median(ys_excess):+.2f}")

    # ---- 写出 ----
    def _csv(rs, path, fields):
        if not rs:
            return
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            f.write(",".join(fields) + "\n")
            for r in rs:
                f.write(",".join(str(r.get(k, "")) for k in fields) + "\n")
        print(f"[OK] {path} ({len(rs)} 行)")

    _csv(rows, os.path.join(args.out_dir, f"{ds}_8_clipping_mechanism.csv"),
         ["dataset", "delta", "name", "clip_frac", "clip_depth",
          "excess_drop_dpsam"])
    _csv(summary, os.path.join(args.out_dir, f"{ds}_8_clipping_summary.csv"),
         ["delta", "predictor", "n", "rho", "p"])

    md = os.path.join(args.out_dir, f"{ds}_I8_clipping_report.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# I-8 暗端饱和截断机制验证 — {ds}\n\n")
        f.write("`excess_drop_dpsam` = (DP-SAM 下降) − (DeepLabV3-R50 下降)，"
                "负值表示 DP-SAM 损失更多。\n\n")
        f.write("| δ | 预测量 | n | ρ / 组中位数 | p |\n|---|---|---|---|---|\n")
        for r in summary:
            f.write(f"| {r['delta']} | {r['predictor']} | {r['n']} | "
                    f"{r['rho']} | {r['p']} |\n")
    print(f"[OK] {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
