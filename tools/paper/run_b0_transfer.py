# -*- coding: utf-8 -*-
"""
实验 B0：跨域冷启动迁移矩阵（新论文方向 P0，零训练 / 纯推理）
=============================================================================
背景
-----------------------------------------------------------------------------
与主论文（协议分解）不同，本队列研究的问题换成：

    「模型在 A 产线训好、直接用到**未见过的 B 产线**时，掉多少？
      目标域标注预算增长时，排序何时翻转？」

已有的 A1–A7 / E1–E7 的 12 个 best.pth 可以直接复用，**不需要重新训练**，
只做跨数据集推理，因此 P0 的成本 < 2 小时。

关键设计决策：二值崩塌（binary collapse）
-----------------------------------------------------------------------------
三个数据集的标签空间不兼容（NEU 4 类 / MT 6 类 / GC10 11 类），
直接把 NEU 训的 4 类头拿去评测 GC10 的 11 类在语义上没有意义。
因此跨域评测统一把**所有缺陷类合并为 1 类**，评测二值分割：

    类别 0 = 背景
    类别 1 = 缺陷（任意缺陷类）

这样迁移矩阵在三个数据集之间可比，且正是工业冷启动场景关心的量：
「能不能把缺陷区域找出来」，而不是「能不能叫对名字」。

同域（src == tgt）时也跑一次多类 mIoU，用来**校验检查点加载正确**：
该数值应复现已发表的结果（见 EXPECTED_SELF 断言表）。

指标
-----------------------------------------------------------------------------
二值：mIoU(bg,defect) / Dice(defect) / IoU(defect) / mPA / HD95
同域附加：多类 mIoU（自检用）

用法
-----------------------------------------------------------------------------
    python -u tools/paper/run_b0_transfer.py              # 全量 12×3
    python -u tools/paper/run_b0_transfer.py --limit 2    # 冒烟：每个模型只评前 2 个目标
    python -u tools/paper/run_b0_transfer.py --only neu   # 只跑 NEU-Seg 为源的 4 个模型

输出：outputs/paper/B0_transfer/matrix.json / matrix.csv
"""

import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from configs.default import build_config                      # noqa: E402
from dpsam.data.datasets import build_dataset, collate_fn     # noqa: E402
from dpsam.engine.evaluator import evaluate                   # noqa: E402
from dpsam.metrics.seg_metrics import SegMetrics              # noqa: E402
from dpsam.utils.accel import (autocast, build_loader,        # noqa: E402
                               recommended_amp_dtype, select_device,
                               to_channels_last)
from dpsam.utils.checkpoint import load_checkpoint            # noqa: E402

from run_generic import PROTOCOL, DATASETS                    # noqa: E402
from baseline_models import build_baseline                    # noqa: E402

OUT = os.path.join("outputs", "paper", "B0_transfer")
IGNORE = 255

# ----------------------------------------------------------------------------
# 12 个源检查点：3 数据集 × 4 模型
#   expected = 已发表的同域 test mIoU（多类，含背景），用于自检
# ----------------------------------------------------------------------------
SOURCES = [
    # ---- NEU-Seg（num_classes=4）----
    dict(key="neu_dpsam_lora", lora=True, src="NEU-Seg", model="dpsam",
         ckpt="outputs/paper/A3_epoch_budget/dpsam_e24/best.pth",
         expected=79.15, note="DP-SAM, 24ep, seed42"),
    dict(key="neu_sam_full", lora=False, src="NEU-Seg", model="dpsam",
         ckpt="outputs/paper/A1_full_ft/sam_full_bb1e-4_e24/best.pth",
         expected=82.34, note="SAM-Full, 24ep, bb lr 1e-4"),
    dict(key="neu_deeplabv3_r50", lora=True, src="NEU-Seg", model="deeplabv3_r50",
         ckpt="outputs/paper/A3_epoch_budget/deeplabv3_r50_e24/best.pth",
         expected=83.54, note="DeepLabV3-R50, 24ep"),
    dict(key="neu_lraspp_mbv3", lora=True, src="NEU-Seg", model="lraspp_mbv3",
         ckpt="outputs/paper/A3_epoch_budget/lraspp_mbv3_e24/best.pth",
         expected=83.39, note="LR-ASPP-MBV3, 24ep"),
    # ---- Magnetic-Tile（num_classes=6）----
    dict(key="mt_dpsam_lora", lora=True, src="Magnetic-Tile", model="dpsam",
         ckpt="outputs/paper/A4_mt_budget/dpsam_e24/best.pth",
         expected=20.50, note="DP-SAM, 24ep"),
    dict(key="mt_sam_full", lora=False, src="Magnetic-Tile", model="dpsam",
         ckpt="outputs/paper/A5_mt_lr/samfull_e24_noES/best.pth",
         expected=23.35, note="SAM-Full, 24ep, no early-stop"),
    dict(key="mt_deeplabv3_r50", lora=True, src="Magnetic-Tile", model="deeplabv3_r50",
         ckpt="outputs/paper/A4_mt_budget/deeplabv3_r50_e24/best.pth",
         expected=37.20, note="DeepLabV3-R50, 24ep"),
    dict(key="mt_lraspp_mbv3", lora=True, src="Magnetic-Tile", model="lraspp_mbv3",
         ckpt="outputs/paper/A4_mt_budget/lraspp_mbv3_e24/best.pth",
         expected=57.11, note="LR-ASPP-MBV3, 24ep"),
    # ---- GC10-DET（num_classes=11）----
    dict(key="gc_dpsam_lora", lora=True, src="GC10-DET", model="dpsam",
         ckpt="outputs/paper/E3_transfer/gc10_dpsam/best.pth",
         expected=18.59, note="DP-SAM, 12ep"),
    dict(key="gc_sam_full", lora=False, src="GC10-DET", model="dpsam",
         ckpt="outputs/paper/A6_gc10/samfull_e12/best.pth",
         expected=22.85, note="SAM-Full, 12ep, bb lr 1e-4"),
    dict(key="gc_deeplabv3_r50", lora=True, src="GC10-DET", model="deeplabv3_r50",
         ckpt="outputs/paper/E3_transfer/gc10_deeplabv3_r50/best.pth",
         expected=31.51, note="DeepLabV3-R50, 12ep"),
    dict(key="gc_lraspp_mbv3", lora=True, src="GC10-DET", model="lraspp_mbv3",
         ckpt="outputs/paper/A6_gc10/lraspp_mbv3_e12/best.pth",
         expected=41.27, note="LR-ASPP-MBV3, 12ep"),
]

TARGETS = ["NEU-Seg", "Magnetic-Tile", "GC10-DET"]


def make_cfg(dataset, image_size=256, batch_size=8, out=None, lora=True):
    ov = dict(PROTOCOL)
    if not lora:
        ov.update({"lora.enabled": False, "train.train_lora": False})
    ov.update({
        "data.dataset": dataset,
        "data.root": os.path.join("data", dataset),
        "data.num_classes": DATASETS[dataset]["num_classes"],
        "sam.image_size": image_size,
        "train.batch_size": batch_size,
        "train.save_dir": out or OUT,
    })
    return build_config(**ov), ov


def build_model(model_name, cfg):
    if model_name == "dpsam":
        from dpsam.models.dp_sam import build_dp_sam
        # 重要：骨架必须与训练时一致。SAM-Full 是用 lora.enabled=False 训出来的，
        # 若用带 LoRA 的骨架加载，检查点里 72 个键对不上（LoRA 分支名不同），
        # 实测 mIoU 会从 82.34 掉到 64.57。因此必须由 lora 开关控制骨架。
        return build_dp_sam(cfg, num_classes=cfg.data.num_classes)
    return build_baseline(model_name, num_classes=cfg.data.num_classes,
                          in_channels=1, pretrained=False)


@torch.no_grad()
def binary_eval(model, loader, device, use_amp, boundary_width=2):
    """跨域二值评测：所有缺陷类合并为一类。

    关键：必须先 model.eval()。否则 BatchNorm 会在推理时用测试批次更新
    running statistics，实测会让后续自检测到的 mIoU 偏低 0.65~4.14
    （DeepLabV3 的 BN 最多，偏差最大）。
    """
    model.eval()
    amp_dtype = recommended_amp_dtype(device)
    metrics = SegMetrics(num_classes=2, include_background=True,
                         boundary_width=boundary_width,
                         hd_percentile=95.0, ignore_index=IGNORE)
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with autocast(use_amp, device.type, amp_dtype):
            out = model(images, target_size=masks.shape[-2:])
        pred = out["pred"]
        pred_bin = (pred > 0).long()
        gt = masks
        gt_bin = torch.where(gt == IGNORE,
                             torch.full_like(gt, IGNORE),
                             (gt > 0).long())
        for b in range(images.shape[0]):
            metrics.update(pred_bin[b].cpu(), gt_bin[b].cpu(), detail=True)
    return metrics.summary()


def main():
    ap = argparse.ArgumentParser("B0 跨域冷启动迁移矩阵")
    ap.add_argument("--limit", type=int, default=0, help="每个模型只评前 N 个目标（冒烟）")
    ap.add_argument("--only", type=str, default="", choices=["", "neu", "mt", "gc"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-selfcheck", action="store_true")
    args = ap.parse_args()

    device = select_device("auto")
    os.makedirs(OUT, exist_ok=True)
    rows = []

    todo = SOURCES
    if args.only:
        todo = [s for s in SOURCES if s["key"].startswith(args.only)]

    print(f"[B0] 跨域迁移矩阵：{len(todo)} 个源检查点 × {len(TARGETS)} 个目标测试集")
    print(f"[B0] 设备 {device} | 输出目录 {OUT}")
    print("[B0] 跨域指标 = 二值（背景 vs 缺陷），同域附加多类 mIoU 自检\n", flush=True)

    for i, s in enumerate(todo, 1):
        ckpt = os.path.join(ROOT, s["ckpt"])
        if not os.path.isfile(ckpt):
            print(f"[B0][{i}/{len(todo)}] 跳过 {s['key']}：检查点不存在 {ckpt}", flush=True)
            continue

        lora_on = bool(s.get("lora", True))
        cfg_src, _ = make_cfg(s["src"], batch_size=args.batch_size,
                              out=os.path.join(OUT, s["key"]), lora=lora_on)
        model = build_model(s["model"], cfg_src)
        # 注意：不能用 dpsam.utils.checkpoint.load_checkpoint —— 实测它会丢权重，
        # 重载后 mIoU 比原值低 0.7~4.1。改用手工 shape 过滤，可精确复现。
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd.get("state_dict", sd))
        _own = model.state_dict()
        _keep = {k: v for k, v in sd.items()
                 if k in _own and _own[k].shape == v.shape}
        _miss = len(_own) - len(_keep)
        model.load_state_dict(_keep, strict=False)
        print(f"[CKPT] {s['key']}: 载入 {len(_keep)} / {len(_own)} 个张量"
              f"（未命中 {_miss}）lora骨架={lora_on}", flush=True)
        model.to(device)
        to_channels_last(model, device)
        use_amp = (s["model"] != "segformer_b0")

        targets = TARGETS[:args.limit] if args.limit else TARGETS
        for tgt in targets:
            cfg_t, _ = make_cfg(tgt, batch_size=args.batch_size)
            ds = build_dataset(cfg_t, "test")
            loader = build_loader(ds, args.batch_size, device, shuffle=False,
                                  num_workers=0, collate_fn=collate_fn)
            t0 = time.time()
            m = binary_eval(model, loader, device, use_amp)
            dt = time.time() - t0
            row = dict(
                source=s["src"], model=s["model"], key=s["key"], target=tgt,
                binary_mIoU=round(float(m.get("mIoU", -1)), 2),
                binary_Dice=round(float(m.get("Dice", -1)), 2),
                binary_mPA=round(float(m.get("mPA", -1)), 2),
                binary_HD95=round(float(m.get("HD95", -1)), 2),
                n=len(ds), seconds=round(dt, 1),
            )
            per = m.get("per_class_IoU") or m.get("IoU")
            if isinstance(per, (list, tuple)) and len(per) >= 2:
                row["defect_IoU"] = round(float(per[1]), 2)
            rows.append(row)
            print(f"[B0] {s['key']:<22s} → {tgt:<14s} "
                  f"bin-mIoU={row['binary_mIoU']:6.2f}  "
                  f"defect-IoU={row.get('defect_IoU', -1):6.2f}  "
                  f"({dt:.0f}s)", flush=True)

        # ---- 同域自检：确认检查点加载无误 ----
        if not args.no_selfcheck:
            cfg_s, _ = make_cfg(s["src"], batch_size=args.batch_size, lora=lora_on)
            ds = build_dataset(cfg_s, "test")
            loader = build_loader(ds, args.batch_size, device, shuffle=False,
                                  num_workers=0, collate_fn=collate_fn)
            m = evaluate(model, loader, cfg_s,
                         class_names=DATASETS[s["src"]]["names"],
                         device=device, amp=use_amp)
            got = float(m.get("mIoU", -1))
            delta = got - float(s["expected"])
            flag = "OK" if abs(delta) < 0.5 else "** 偏差过大，检查检查点 **"
            print(f"[B0][自检] {s['key']:<22s} 多类 mIoU={got:6.2f} "
                  f"（已发表 {s['expected']}，差 {delta:+.2f}）{flag}", flush=True)
            rows.append(dict(source=s["src"], model=s["model"], key=s["key"],
                             target=s["src"] + " [multiclass selfcheck]",
                             binary_mIoU=round(got, 2), binary_Dice=-1,
                             binary_mPA=-1, binary_HD95=-1,
                             n=len(ds), seconds=-1))
        print("", flush=True)

    with open(os.path.join(OUT, "matrix.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "matrix.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[B0] 完成，{len(rows)} 条记录 → {OUT}/matrix.csv")


if __name__ == "__main__":
    main()
