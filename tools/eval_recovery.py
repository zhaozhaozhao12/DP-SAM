# -*- coding: utf-8 -*-
"""
成像端补偿实验（I 系列：I-6 的扩展）
=============================================================================
问题：DP-SAM 相对基线的优势（噪声下 +20 mIoU 量级）究竟来自哪里？

两种解释，本实验用来区分它们：

  解释 A（语义先验）   冻结的 SAM 编码器带来形状/语义先验，噪声下更稳。
  解释 B（隐式低通）   编码器的低通特性本身就在抑制高频噪声，
                       相当于内置了一个去噪器 —— 那么一旦显式加去噪器，
                       基线的差距应被大幅填平。

做法：对同一批已训练权重，跑「退化 → 成像端补偿」的流水线。
补偿算子对**所有模型完全一致**，因此比较是公平的。

两条轴：
  照度轴  illumination δ=−0.30（训练增强的边界）→ 重标定 / CLAHE / 直方图均衡 / γ校正
  噪声轴  gaussian σ=20 与 stripe 20 → 中值 / 高斯低通 / 双边滤波

判读方式：
  recovery = (mIoU_补偿后 − mIoU_退化) / (mIoU_干净 − mIoU_退化)
  若补偿对「基线」的 recovery 明显高于对 DP-SAM，则解释 B 成立。

用法：
    python tools/eval_recovery.py --dataset NEU-Seg \
        --models dpsam,deeplabv3_r50,unet
"""

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import csv      # noqa: E402
import glob     # noqa: E402
import json     # noqa: E402
import time     # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _common import (CLASS_NAMES, add_common_args, make_config,  # noqa: E402
                     parse_overrides)
from dpsam.data.datasets import build_dataset, collate_fn         # noqa: E402
from dpsam.engine.evaluator import evaluate                       # noqa: E402
from dpsam.metrics.seg_metrics import format_metrics              # noqa: E402
from dpsam.utils.accel import (build_loader, empty_cache,         # noqa: E402
                               peak_memory_mb, reset_peak_memory,
                               select_device)
from dpsam.utils.checkpoint import load_checkpoint                # noqa: E402
from eval_corrupt import (_default_classes, _load_run_overrides,  # noqa: E402
                          build_eval_model)


def _dim(dataset):
    return {"NEU-Seg": 256, "Magnetic-Tile": 256, "GC10-DET": 256}.get(dataset, 256)


# 流水线定义：(标签, [(算子, 等级), ...])。空列表 = 干净基线。
ILLUM = [("illumination", -0.30)]
ILLUM15 = [("illumination", -0.15)]        # 不产生饱和截断的轻度偏移
NOISE = [("gaussian_noise", 20)]
STRIPE = [("stripe_noise", 20)]
JPEG30 = [("jpeg", 30)]                        # 块状 + 振铃（信息破坏）
RES05 = [("resolution", 0.5)]                  # 面积降采样 + 双三次重建（低通）
RESNN05 = [("resolution_nearest", 0.5)]        # 面积降采样 + 最近邻重建（块状混叠）

PIPELINES = [
    ("clean", []),
    # ---- 照度轴，δ = −0.30（有饱和截断）----
    ("illum-0.30", ILLUM),
    ("illum-0.30+rescale", ILLUM + [("rescale01", 1)]),
    ("illum-0.30+clahe2", ILLUM + [("clahe", 2.0)]),
    ("illum-0.30+histeq", ILLUM + [("hist_eq", 1)]),
    ("illum-0.30+gamma0.7", ILLUM + [("gamma_corr", 0.7)]),
    ("illum-0.30+bilat1", ILLUM + [("bilat_denoise", 1)]),
    # ---- 照度轴，δ = −0.15（无截断）——对照组 ----
    # 这里的关键是 illum-0.15+inv：用**精确逆算子**把色调推回去。
    # 若它不能还原干净精度，则说明损失不是色调层面的问题；
    # 若能还原，则 δ=−0.30 的不可逆部分只能归因于饱和截断。
    ("illum-0.15", ILLUM15),
    ("illum-0.15+inv", ILLUM15 + [("illumination", 0.15)]),
    ("illum-0.15+rescale", ILLUM15 + [("rescale01", 1)]),
    ("illum-0.15+clahe2", ILLUM15 + [("clahe", 2.0)]),
    # ---- 高斯噪声轴 ----
    ("gauss20", NOISE),
    ("gauss20+median3", NOISE + [("median_denoise", 3)]),
    ("gauss20+gauss1.5", NOISE + [("gauss_denoise", 1.5)]),
    ("gauss20+bilat1", NOISE + [("bilat_denoise", 1)]),
    # ---- 条纹噪声轴 ----
    ("stripe20", STRIPE),
    ("stripe20+median5", STRIPE + [("median_denoise", 5)]),
    ("stripe20+bilat7", STRIPE + [("bilat_denoise", 7)]),
    # ---- 信息破坏族（阶段 1 的负面结果所在：DP-SAM 在这里反而落后）----
    # 三条轴的补偿方向**相反**，这是本组的设计要点：
    #   · jpeg30 / res0.5 丢失的是高频细节 → 用 unsharp 补；
    #   · resnn0.5 多出来的是重建伪影（块状高频）→ 用低通/抗锯齿抑；
    # 若两者都失效，说明 DP-SAM 在 lossy 族上的落后不是输入端可修的，
    # 从而否定「加条高频支路就能解决」的 HFB 设想（决策点 D1）。
    ("jpeg30", JPEG30),
    ("jpeg30+median3", JPEG30 + [("median_denoise", 3)]),
    ("jpeg30+bilat1", JPEG30 + [("bilat_denoise", 1)]),
    ("jpeg30+gauss0.8", JPEG30 + [("gauss_denoise", 0.8)]),
    ("jpeg30+unsharp1", JPEG30 + [("unsharp", 1.0)]),
    ("jpeg30+unsharp2", JPEG30 + [("unsharp", 2.0)]),
    ("res0.5", RES05),
    ("res0.5+unsharp1", RES05 + [("unsharp", 1.0)]),
    ("res0.5+unsharp2", RES05 + [("unsharp", 2.0)]),
    ("res0.5+bilat1", RES05 + [("bilat_denoise", 1)]),
    ("resnn0.5", RESNN05),
    ("resnn0.5+gauss0.8", RESNN05 + [("gauss_denoise", 0.8)]),
    ("resnn0.5+median3", RESNN05 + [("median_denoise", 3)]),
    ("resnn0.5+bilat1", RESNN05 + [("bilat_denoise", 1)]),
    ("resnn0.5+unsharp1", RESNN05 + [("unsharp", 1.0)]),
    # ---- 关键对照：锐化施加在**干净**图像上 ----
    # 没有这一组，上面 lossy 族的结论有两种解释无法区分：
    #   (a) unsharp 补偿了降采样/压缩丢掉的高频（"修复"说）；
    #   (b) DP-SAM 本来就偏好高频增强，与是否退化无关（"偏好"说）。
    # 若 clean+unsharp 同样抬升 DP-SAM，则 (b) 成立，(a) 的因果叙述须改写。
    ("clean+unsharp1", [("unsharp", 1.0)]),
    ("clean+unsharp2", [("unsharp", 2.0)]),
    ("clean+bilat1", [("bilat_denoise", 1)]),
]

# 每个退化轴对应的基准退化流水线名（汇总时用来算恢复率）
DEG_LABEL = {"illumination": "illum-0.30", "gaussian_noise": "gauss20",
             "stripe_noise": "stripe20"}
# 例外：以 illum-0.15 为基准的那几条
DEG_LABEL_OVERRIDE = {"illum-0.15+inv": "illum-0.15",
                      "illum-0.15+rescale": "illum-0.15",
                      "illum-0.15+clahe2": "illum-0.15"}

# 纯退化流水线（不含任何补偿步骤）——每条补偿流水线以它为基准算恢复率。
# 顺序无关，下面按「最长匹配前缀」取基准。
BASE_PIPELINES = ("gauss20", "stripe20", "illum-0.30", "illum-0.15",
                  "jpeg30", "res0.5", "resnn0.5", "clean")

# 恢复率有意义所需的最小性能间隔（mIoU 点）。
# 取 1.0：δ=−0.15 这条对照轴上多数模型的 gap 不足 1 点（DeepLabV3-R50 只有
# 0.008），此时百分比会被分母放大成 −1000% 量级的数值噪声，
# 应当判定为「无定义」而不是「 compliment 极差」。绝对增益仍在同表给出。
GAP_MIN = 1.0


def base_label(lb: str):
    """
    求流水线 lb 对应的纯退化基准。

    **不能用「首个算子名 → DEG_LABEL」的老办法**：illum-0.15 与
    illum-0.30 的首个算子都是 illumination，会把 δ=−0.15 这条纯退化流水线
    误判成 δ=−0.30 的补偿项，恢复率被算成 94.6% 这种虚高值。
    改用最长前缀匹配：lb 等于某个基准、或形如「基准+补偿」时取该基准。
    """
    cands = [b for b in BASE_PIPELINES if lb == b or lb.startswith(b + "+")]
    if not cands:
        return DEG_LABEL_OVERRIDE.get(lb) or None
    return max(cands, key=len)


def _tag(label):
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in label)


def _run(model, device, cfg, args, label, ops):
    ds = build_dataset(cfg, args.split)
    if ops:
        ds.corruption = list(ops)                 # 列表 → datasets 走 apply_pipeline
    print(f"\n[Eval] {args.model} @ {args.dataset} | 流水线={label} "
          f"| ops={ops} | n={len(ds)}")
    loader = build_loader(ds, args.batch_size, device, shuffle=False,
                          num_workers=cfg.data.num_workers, collate_fn=collate_fn)
    t0 = time.time()
    metrics = evaluate(model, loader, cfg,
                       class_names=CLASS_NAMES.get(args.dataset),
                       device=device, save_vis=False,
                       max_detail_samples=None, per_image=args.per_image)
    elapsed = time.time() - t0
    print(format_metrics(metrics, CLASS_NAMES.get(args.dataset)))

    per_image = metrics.pop("per_image", None)
    rec = {"model": args.model, "dataset": args.dataset, "split": args.split,
           "pipeline": label, "ops": [list(o) for o in ops],
           "n_samples": len(ds), "image_size": cfg.sam.image_size,
           "ckpt": args.ckpt, "eval_seconds": round(elapsed, 2),
           "peak_memory_mb": round(peak_memory_mb(device), 1),
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "metrics": metrics}
    if per_image is not None:
        rec["per_image"] = per_image
    out_dir = os.path.join(args.save_dir, _tag(label))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{args.dataset}_{args.model}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    print(f"  → {out}")
    del loader
    empty_cache(device)
    return metrics["mIoU"]


def main():
    ap = argparse.ArgumentParser("成像端补偿实验")
    add_common_args(ap)
    ap.add_argument("--models", type=str, default="dpsam,deeplabv3_r50,unet")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--per-image", action="store_true", default=True)
    ap.add_argument("--save-dir", type=str, default="outputs/paper/recovery")
    ap.add_argument("--only", type=str, default="",
                    help="只跑名称含该子串的流水线（调试用）")
    ap.add_argument("--summarize-only", action="store_true",
                    help="跳过评估，只从磁盘读回结果重算恢复率汇总"
                         "（修了汇总逻辑之后不必重跑 7 模型 × 18 流水线）")
    args, unknown = ap.parse_known_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    plans = [(lb, ops) for lb, ops in PIPELINES
             if not args.only or args.only in lb]
    print(f"[Plan] {len(models)} 个模型 × {len(plans)} 条流水线")
    if args.summarize_only:
        print("[Plan] --summarize-only：跳过评估，直接进入磁盘读回 + 恢复率汇总")

    # summarize_only 时不跑评估：让下面的模型循环变空，控制流自然落到
    # 「汇总：恢复率」段，避免把汇总逻辑复制一份。
    summary = {}
    for m in ([] if args.summarize_only else models):
        args.model = m
        ck = {"dpsam": "dpsam", "deeplabv3_r50": "deeplabv3_r50",
              "unet": "unet", "fcn_r50": "fcn_r50",
              "segformer_b0": "segformer_b0",
              "deeplabv3_mbv3": "deeplabv3_mbv3",
              "lraspp_mbv3": "lraspp_mbv3"}.get(m, m)
        args.ckpt = f"outputs/paper/E2_baseline/{ck}/best.pth"
        if not os.path.isfile(args.ckpt):
            print(f"[SKIP] {m}：检查点不存在 {args.ckpt}")
            continue

        run_ov = _load_run_overrides(args.ckpt)
        cfg = make_config(args, {**run_ov, **parse_overrides(unknown)})
        cfg.sam.image_size = args.image_size or _dim(args.dataset)
        cfg.data.num_classes = args.num_classes or _default_classes(args.dataset)
        device = select_device(cfg.train.device)

        reset_peak_memory(device)
        model, device = build_eval_model(m, cfg, cfg.data.num_classes,
                                         args.ckpt, device)
        model.eval()

        for lb, ops in plans:
            try:
                mi = _run(model, device, cfg, args, lb, ops)
                summary.setdefault(lb, {})[m] = round(mi, 3)
            except Exception as e:
                print(f"[ERROR] {m} / {lb} 失败：{e!r}")
                summary.setdefault(lb, {})[m] = None
                empty_cache(device)
        del model
        empty_cache(device)

    # ---- 汇总：恢复率 ----
    # 从**磁盘**读回结果，而不是用本轮内存里的 summary。这样支持分批运行：
    # 先跑一部分流水线，之后再补跑其余，最后统一汇总，不必重跑已有条件。
    os.makedirs(args.save_dir, exist_ok=True)
    disk = {}
    for f in glob.glob(os.path.join(args.save_dir, "*", f"{args.dataset}_*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        disk[(d["pipeline"], d["model"])] = d["metrics"]["mIoU"]

    def _m(lb, m):
        return disk.get((lb, m))

    rows = []
    for lb, ops in PIPELINES:
        if lb == "clean":
            continue
        deg_lb = base_label(lb)
        if deg_lb is None or deg_lb == lb:
            continue                      # 这条本身就是纯退化，不是补偿
        for m in models:
            c, d, r = _m("clean", m), _m(deg_lb, m), _m(lb, m)
            if None in (c, d, r):
                continue
            gap = c - d
            rows.append({
                "pipeline": lb, "model": m,
                "mIoU_clean": round(c, 3), "mIoU_degraded": round(d, 3),
                "mIoU_compensated": round(r, 3),
                "gap_clean_to_deg": round(gap, 3),
                "gain_from_compensation": round(r - d, 3),
                # gap 过小时恢复率的分母趋于 0，比值会被放大成 ±几万% 的数值噪声。
                # 这不是「补偿极好/极坏」，而是该退化档对模型几乎没有影响、
                # 恢复率本身无定义（如 δ=−0.15 下 DeepLabV3-R50 的 gap 仅 0.008）。
                "gap_too_small": bool(abs(gap) < GAP_MIN),
                "recovery_pct": (round(100.0 * (r - d) / gap, 1)
                                 if abs(gap) >= GAP_MIN else None),
            })
    if rows:
        csvp = os.path.join(args.save_dir, f"{args.dataset}_recovery.csv")
        with open(csvp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[OK] {csvp} ({len(rows)} 行)")

        # Markdown
        lines = [f"# 成像端补偿实验 — {args.dataset}", "",
                 "`recovery_pct` = (补偿后 − 退化) / (干净 − 退化) × 100，"
                 "即补偿挽回了多少比例的损失。", "",
                 f"> 当 `gap_clean_to_deg` < {GAP_MIN} mIoU（该退化对模型几乎无影响）时，"
                 "恢复率的分母趋零、百分比失去意义，记为 `—`；"
                 "此时应以 `gain_from_compensation` 的绝对值判断。", "",
                 "| 流水线 | 模型 | 干净 | 退化 | 补偿后 | 补偿增益 | 恢复率% |",
                 "|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(
                f"| {r['pipeline']} | {r['model']} | {r['mIoU_clean']} | "
                f"{r['mIoU_degraded']} | {r['mIoU_compensated']} | "
                f"{r['gain_from_compensation']:+} | "
                f"{r['recovery_pct'] if r['recovery_pct'] is not None else '—'} |")
        lines.append("")
        mdp = os.path.join(args.save_dir, f"{args.dataset}_recovery_report.md")
        with open(mdp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[OK] {mdp}")

        print(f"\n【恢复率汇总（%损失被补偿挽回）】")
        hdr = f"{'流水线':22s}" + "".join(f"{m[:14]:>16s}" for m in models)
        print(hdr)
        for lb, _ in plans:
            if lb == "clean":
                continue
            cells = []
            for m in models:
                r = next((x for x in rows if x["pipeline"] == lb and x["model"] == m), None)
                cells.append(f"{r['recovery_pct']:>15.1f}" if r and r["recovery_pct"] is not None
                             else f"{'—':>15s}")
            print(f"{lb:22s}" + "".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
