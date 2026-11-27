# -*- coding: utf-8 -*-
"""
显著性统计分析（SCI 三/四区审稿必答项）
=============================================================================
两类分析：
    1) **配对样本 t 检验**：对同一测试集逐张计算图像级 mIoU，
       比较 DP-SAM 与基线的逐张差异，样本量 = 测试集图像数（NEU-Seg 840 张）。
       配对设计消除了「图像难易程度」这一混淆变量，是分割论文的标准做法。
    2) **多种子重复实验**：不同随机种子下的 mean ± std，并给出 95% 置信区间。

用法：
    python tools/paper/stats.py paired --model-a dpsam --ckpt-a path/best.pth \
        --model-b deeplabv3_r50 --ckpt-b path/best.pth --split test
    python tools/paper/stats.py seeds --pattern "outputs/paper/E6_seed/*"
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from scipy import stats  # noqa: E402

from configs.default import build_config                    # noqa: E402
from dpsam.data.datasets import build_dataset, collate_fn   # noqa: E402
from dpsam.utils.accel import build_loader, select_device   # noqa: E402
from dpsam.utils.checkpoint import load_checkpoint          # noqa: E402

from run_generic import (DATASETS, PROTOCOL, build_model)   # noqa: E402


def _load_model(model_name, ckpt, dataset, device, variant=""):
    cfg_ov = dict(PROTOCOL)
    cfg_ov.update({
        "data.dataset": dataset,
        "data.root": os.path.join("data", dataset),
        "data.num_classes": DATASETS[dataset]["num_classes"],
        "sam.image_size": 256,
        "train.save_dir": "outputs/_stats",
    })
    if variant:
        from configs.default import ablation_variant
        cfg_ov.update(ablation_variant(variant))
    cfg = build_config(**cfg_ov)

    class A:  # 轻量替身，复用 run_generic.build_model
        model = model_name
        variant = variant
        no_pretrained = False
    if model_name == "dpsam":
        model = build_model(A, cfg)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd.get("state_dict", sd))
        own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        missing = model.load_state_dict(sd, strict=False)
        n_skip = len(own) - len(sd)
        print(f"[Load] {ckpt}: 载入 {len(sd)} 个张量，跳过 {n_skip} 个（形状/缺失）")
    else:
        model = build_baseline_local(model_name, cfg)
        load_checkpoint(ckpt, model, map_location="cpu", strict=False)
    model.to(device).eval()
    return model, cfg


def build_baseline_local(name, cfg):
    from baseline_models import build_baseline
    return build_baseline(name, num_classes=cfg.data.num_classes,
                          in_channels=1, pretrained=False)


@torch.no_grad()
def per_image_miou(model, loader, num_classes, device, amp=True):
    """逐张图像的 mIoU（对“该图 GT 中出现的类别”取平均，背景恒参与）。"""
    model.eval()
    scores = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(images, target_size=masks.shape[-2:])
        pred = out["pred"]
        for b in range(images.shape[0]):
            p = pred[b].cpu().numpy().astype(np.int64)
            g = masks[b].cpu().numpy().astype(np.int64)
            ious = []
            for c in range(num_classes):
                inter = np.logical_and(p == c, g == c).sum()
                union = np.logical_or(p == c, g == c).sum()
                if (g == c).sum() > 0:          # 仅统计 GT 中出现的类别
                    ious.append(inter / union if union > 0 else 0.0)
            scores.append(float(np.mean(ious)) if ious else 0.0)
    return np.array(scores)


def cmd_paired(a):
    device = select_device("cuda")
    ma, cfga = _load_model(a.model_a, a.ckpt_a, a.dataset, device, a.variant_a)
    loader, n = build_split(cfga, a.split, a.batch_size, device)
    sa = per_image_miou(ma, loader, cfga.data.num_classes, device, amp=not a.no_amp_a)
    print(f"[A] {a.model_a}: mean {sa.mean():.4f} ± {sa.std(ddof=1):.4f}")
    del ma
    torch.cuda.empty_cache()

    mb, cfgb = _load_model(a.model_b, a.ckpt_b, a.dataset, device, a.variant_b)
    sb = per_image_miou(mb, loader, cfgb.data.num_classes, device, amp=not a.no_amp_b)
    print(f"[B] {a.model_b}: mean {sb.mean():.4f} ± {sb.std(ddof=1):.4f}")

    d = sa - sb
    t, p = stats.ttest_rel(sa, sb)
    # 非正态时给出 Wilcoxon 作为稳健性佐证
    try:
        w, pw = stats.wilcoxon(sa, sb)
    except Exception:
        w, pw = float("nan"), float("nan")
    cohen_d = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(),
                          scale=stats.sem(d))
    out = {
        "dataset": a.dataset, "split": a.split, "n_images": int(n),
        "model_a": a.model_a, "model_b": a.model_b,
        "miou_a_mean": float(sa.mean()), "miou_a_std": float(sa.std(ddof=1)),
        "miou_b_mean": float(sb.mean()), "miou_b_std": float(sb.std(ddof=1)),
        "diff_mean": float(d.mean()),
        "diff_95CI": [float(ci[0]), float(ci[1])],
        "paired_t": float(t), "paired_p": float(p),
        "wilcoxon_W": float(w), "wilcoxon_p": float(pw),
        "cohens_d": float(cohen_d),
        "win_rate": float((d > 0).mean()),
    }
    print("\n========== 配对显著性检验 ==========")
    print(f"  n = {n} 张测试图像")
    print(f"  ΔmIoU = {d.mean()*100:+.2f} %  (95% CI "
          f"[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}])")
    print(f"  配对 t 检验: t = {t:.3f}, p = {p:.3e}")
    print(f"  Wilcoxon  : W = {w:.1f}, p = {pw:.3e}")
    print(f"  Cohen's d = {cohen_d:.3f}   胜率 = {(d > 0).mean()*100:.1f}%")
    os.makedirs("outputs/paper", exist_ok=True)
    with open("outputs/paper/significance_test.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    np.save("outputs/paper/_per_image_a.npy", sa)
    np.save("outputs/paper/_per_image_b.npy", sb)
    print("[Saved] outputs/paper/significance_test.json")


def build_split(cfg, split, batch_size, device):
    ds = build_dataset(cfg, split)
    loader = build_loader(ds, batch_size, device, shuffle=False,
                          num_workers=0, collate_fn=collate_fn)
    return loader, len(ds)


def cmd_seeds(a):
    rows = []
    for d in sorted(glob.glob(a.pattern)):
        rp = os.path.join(d, "result.json")
        if not os.path.isfile(rp):
            continue
        with open(rp, encoding="utf-8") as f:
            r = json.load(f)
        rows.append({
            "name": os.path.basename(d),
            "seed": r.get("seed"),
            "test_mIoU": r.get("test", {}).get("mIoU"),
            "test_tta_mIoU": r.get("test_tta", {}).get("mIoU"),
        })
    print(f"{'实验':<28s}{'seed':>6s}{'mIoU':>9s}{'mIoU(TTA)':>11s}")
    for r in rows:
        print(f"{r['name']:<28s}{str(r['seed']):>6s}"
              f"{r['test_mIoU'] or 0:>9.2f}{r['test_tta_mIoU'] or 0:>11.2f}")
    vals = np.array([r["test_mIoU"] for r in rows if r["test_mIoU"] is not None])
    if len(vals) > 1:
        mean, sd = vals.mean(), vals.std(ddof=1)
        half = stats.t.ppf(0.975, len(vals) - 1) * stats.sem(vals)
        print(f"\n  n={len(vals)}  mean = {mean:.2f} ± {sd:.2f}  "
              f"(95% CI [{(mean-half):.2f}, {(mean+half):.2f}])")
        with open("outputs/paper/multi_seed_stats.json", "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "mean": float(mean), "std": float(sd),
                       "ci95": [float(mean - half), float(mean + half)]},
                      f, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser("显著性分析")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("paired")
    pa.add_argument("--model-a", required=True)
    pa.add_argument("--ckpt-a", required=True)
    pa.add_argument("--variant-a", default="")
    pa.add_argument("--no-amp-a", action="store_true")
    pa.add_argument("--model-b", required=True)
    pa.add_argument("--ckpt-b", required=True)
    pa.add_argument("--variant-b", default="")
    pa.add_argument("--no-amp-b", action="store_true")
    pa.add_argument("--dataset", default="NEU-Seg")
    pa.add_argument("--split", default="test")
    pa.add_argument("--batch-size", type=int, default=8)
    pa.set_defaults(func=cmd_paired)

    ps = sub.add_parser("seeds")
    ps.add_argument("--pattern", default="outputs/paper/E6_seed/*")
    ps.set_defaults(func=cmd_seeds)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
