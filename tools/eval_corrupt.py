# -*- coding: utf-8 -*-
"""
退化条件下的评估入口（I 系列实验：I-1c / I-2 / I-3 / I-4 / I-5）
=============================================================================
在「加载已训练权重 + 测试时注入成像退化」的模式下评估单个模型。

**不训练，只推理** —— 这是 I 系列实验能把 GPU 预算压到小时级的关键：
E1–E7 的 7 个主对比模型权重都完整保留在 outputs/paper/E2_baseline/，
一次测试集推理（840 张）对 DP-SAM 只要 28.5 秒。

设计要点
-----------------------------------------------------------------------------
· 退化由 ``ds.corruption`` 注入，施加在原始分辨率、uint8 域，
  且按图像文件名派生随机种子，保证 7 个模型看到逐像素一致的退化图。
· ``--per-image`` 打开后逐图记录指标，这是配对显著性检验与 I-5 尺寸分桶
  的唯一数据来源；正式实验必须开启。
· 每次运行额外采样若干张图，报告该退化档位的 PSNR / SNR / SSIM，
  使「等级」可被换算成可引用的图像质量数字。

用法
-----------------------------------------------------------------------------
    # 干净基线（衰减曲线的零点）
    python tools/eval_corrupt.py --dataset NEU-Seg --model dpsam \
        --ckpt outputs/paper/E2_baseline/dpsam/best.pth --corrupt none --per-image

    # 高斯噪声 σ=20
    python tools/eval_corrupt.py --dataset NEU-Seg --model dpsam \
        --ckpt outputs/paper/E2_baseline/dpsam/best.pth \
        --corrupt gaussian_noise --level 20 --per-image

    # 基线模型（自动走 build_baseline，不需要 SAM 权重）
    python tools/eval_corrupt.py --dataset NEU-Seg --model deeplabv3_r50 \
        --ckpt outputs/paper/E2_baseline/deeplabv3_r50/best.pth \
        --corrupt illumination --level -0.30 --per-image
"""

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from _common import (CLASS_NAMES, _cast, add_common_args,  # noqa: E402
                     make_config, make_model, parse_overrides)
from dpsam.data.corruptions import CORRUPTIONS, apply_corruption, psnr, snr, ssim  # noqa: E402
from dpsam.data.datasets import build_dataset, collate_fn       # noqa: E402
from dpsam.data.preprocess import imread                        # noqa: E402
from dpsam.engine.evaluator import evaluate                     # noqa: E402
from dpsam.metrics.seg_metrics import format_metrics            # noqa: E402
from dpsam.utils.accel import build_loader, peak_memory_mb, reset_peak_memory, select_device  # noqa: E402
from dpsam.utils.checkpoint import load_checkpoint              # noqa: E402

# E2_baseline 主对比的 7 个模型（与论文 Table 6 一致）
ALL_MODELS = ["dpsam", "unet", "fcn_r50", "deeplabv3_r50",
              "deeplabv3_mbv3", "lraspp_mbv3", "segformer_b0"]

# 各数据集在主对比中使用的分辨率（论文 §4.4：统一 256×256）
DATASET_IMAGE_SIZE = {"NEU-Seg": 256, "Magnetic-Tile": 256, "GC10-DET": 256}


def _load_run_overrides(ckpt_path):
    """
    从检查点同级的 run_config.json 取回训练时的 overrides。

    **这一步不可省略**。检查点里 LoRA 各层的秩由训练时的
    ``lora.r_max / r_min / depth_decay`` 决定；若加载时用默认配置重建，
    秩会对不上（默认 r_max=32，而 E2 主对比用的是深度递减 16→4），
    load 会抛出满屏 size mismatch，最终拿到的是一个部分加载的残缺模型。
    """
    d = os.path.dirname(os.path.abspath(ckpt_path))
    rc = os.path.join(d, "run_config.json")
    if not os.path.isfile(rc):
        return {}
    try:
        with open(rc, "r", encoding="utf-8") as f:
            cfg_json = json.load(f)
        ov = dict(cfg_json.get("overrides", {}) or {})
        # run_config.json 里所有值都是**字符串**（如 "lora.r_max": "16"、
        # "lora.target_modules": "('q', 'v')"）。必须走与命令行相同的 _cast
        # 还原类型，否则 r_max 会保持字符串，rank_schedule 里做乘法时报
        # "can't multiply sequence by non-int"。
        out = {}
        for k, v in ov.items():
            try:
                out[k] = _cast(v)
            except Exception:
                out[k] = v
        # 兜底：target_modules 必须是 tuple，模型构建按它判断注入位置
        if "lora.target_modules" in out and not isinstance(
                out["lora.target_modules"], tuple):
            out["lora.target_modules"] = tuple(out["lora.target_modules"])
        return out
    except Exception as e:
        print(f"[WARN] 读取 {rc} 失败（{e}），将使用默认配置重建模型")
        return {}


def _align_level(corrupt, level):
    """把命令行传入的等级对齐到注册表中的原生类型（jpeg/bitdepth 为整数档）。"""
    if corrupt not in CORRUPTIONS:
        return level
    for cand in CORRUPTIONS[corrupt]["levels"]:
        if abs(float(cand) - float(level)) < 1e-9:
            return cand
    return level


def _measure_strength(ds, corrupt, level, n=30):
    """采样若干图，报告该退化档位的 PSNR / SNR / SSIM 均值。"""
    if corrupt == "none":
        return {"PSNR": None, "SNR": None, "SSIM": 1.0, "n": 0}
    idxs = list(range(0, len(ds), max(1, len(ds) // n)))[:n]
    P, S, Q = [], [], []
    for i in idxs:
        path = ds.samples[i][0]
        try:
            clean = imread(path, grayscale=True)
        except Exception:
            continue
        deg = apply_corruption(clean, corrupt, level, os.path.basename(path))
        P.append(psnr(clean, deg))
        S.append(snr(clean, deg))
        Q.append(ssim(clean, deg))
    if not P:
        return {"PSNR": None, "SNR": None, "SSIM": None, "n": 0}

    def _safe(v):
        v = [x for x in v if not np.isinf(x)]
        return round(float(np.mean(v)), 3) if v else None

    return {"PSNR": _safe(P), "SNR": _safe(S),
            "SSIM": round(float(np.mean(Q)), 5), "n": len(P)}


def build_eval_model(name, cfg, num_classes, ckpt, device):
    """构建待评估模型：DP-SAM 走 make_model，其余走 build_baseline。"""
    if name == "dpsam":
        model, device = make_model(cfg, device=device, ckpt=ckpt)
        return model, device

    from tools.paper.baseline_models import build_baseline
    # 推理阶段不需要预训练骨干：权重即将被检查点覆盖
    net = build_baseline(name, num_classes=num_classes, in_channels=1,
                         pretrained=False, verbose=False)
    if ckpt and os.path.isfile(ckpt):
        load_checkpoint(ckpt, net, map_location="cpu", strict=False)
        print(f"[CKPT] 载入 {ckpt}")
    else:
        print(f"[WARN] 未找到检查点 {ckpt}，将使用随机初始化权重")
    net.to(device)
    return net, device


def main():
    p = argparse.ArgumentParser("退化条件下的评估")
    add_common_args(p)
    p.add_argument("--model", type=str, default="dpsam", choices=ALL_MODELS)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--corrupt", type=str, default="none",
                   help="退化算子名；none 表示干净基线；all 表示遍历全部算子")
    p.add_argument("--level", type=str, default="0.0",
                   help="退化等级；填 all 表示遍历该算子的全部档位"
                        "（字符串类型是为了兼容 all 与负数档位）")
    p.add_argument("--per-image", action="store_true",
                   help="逐图记录指标（正式实验必须开启）")
    p.add_argument("--save-dir", type=str, default="outputs/paper/I")
    p.add_argument("--probe-n", type=int, default=30, help="退化强度采样图数")
    p.add_argument("--detail-limit", type=int, default=-1,
                   help="BIoU/HD95 与尺寸分桶的样本数上限；-1 表示全量（默认）。"
                        "配置里默认只算 200 个样本——那是训练时为加速验证设的，"
                        "I 系列实验需要全量：逐图记录被截断后，尺寸分桶会丢掉"
                        "长尾样本，配对检验也会变成对子集的检验。")
    p.add_argument("--prep", type=str, default="",
                   help="前置算子（在退化**之前**施加），格式 'op:level'，"
                        "多个用逗号分隔。用于检验「输入端预处理」的效果，"
                        "例如 --prep unsharp:1.0。留空表示不加。")
    p.add_argument("--prep-tag", type=str, default="prep",
                   help="前置算子实验的输出目录前缀，避免覆盖无前置算子的结果")
    args, unknown = p.parse_known_args()

    if args.prep:
        parsed = []
        for item in args.prep.split(","):
            item = item.strip()
            if not item:
                continue
            op, _, lv = item.partition(":")
            parsed.append((op.strip(), _cast(lv.strip())))
        args.prep = parsed or None
    else:
        args.prep = None

    # 配置优先级：命令行 overrides > 训练时 run_config.json > 代码默认值。
    # 训练时的 overrides 作为基底，保证 LoRA 秩等结构性配置与检查点一致。
    run_ov = _load_run_overrides(args.ckpt) if args.ckpt else {}
    cfg = make_config(args, {**run_ov, **parse_overrides(unknown)})
    # 强制使用主对比的分辨率，避免 DATASET_DEFAULTS(512/1024) 与 E2 不一致
    cfg.sam.image_size = args.image_size or DATASET_IMAGE_SIZE.get(args.dataset, 256)
    cfg.data.num_classes = args.num_classes or _default_classes(args.dataset)

    device = select_device(cfg.train.device)

    # ---- 展开要跑的 (算子, 等级) 清单 ----
    plan = _expand_plan(args)
    print(f"[Plan] {args.model} @ {args.dataset}：共 {len(plan)} 个条件")

    # ---- 模型只构建一次，跑完所有退化档 ----
    # 单次模型加载约 15–20 s；若每个档位各起一次进程，48 档 × 7 模型会白白
    # 多花 1.5 小时。这里让模型常驻，只重建 dataset 与 loader。
    reset_peak_memory(device)
    model, device = build_eval_model(args.model, cfg, cfg.data.num_classes,
                                     args.ckpt, device)
    model.eval()

    t_start = time.time()
    done, failed = 0, []
    for corrupt, level in plan:
        try:
            _run_one_condition(model, device, cfg, args, corrupt, level)
            done += 1
        except Exception as e:                       # 容错：单档失败不中断整轮
            failed.append((corrupt, level, repr(e)))
            print(f"[ERROR] {corrupt}={level} 失败：{e!r}")
            torch.cuda.empty_cache()

    print("\n" + "=" * 68)
    print(f"完成 {done}/{len(plan)} 个条件，耗时 {time.time() - t_start:.0f} s")
    if failed:
        print(f"失败 {len(failed)} 项：")
        for c, l, e in failed:
            print(f"  {c}={l}: {e}")
    return 1 if failed else 0


def _expand_plan(args):
    """把 --corrupt / --level 展开成 [(算子, 等级), ...]。"""
    if args.corrupt == "all":
        names = list(CORRUPTIONS)
    elif args.corrupt == "none":
        names = ["none"]
    else:
        if args.corrupt not in CORRUPTIONS:
            raise SystemExit(f"未知退化算子 {args.corrupt}，可选：{list(CORRUPTIONS)}")
        names = [args.corrupt]

    # 干净基线必须始终排在最前并被执行一次：所有退化档位的配对检验都以
    # 它为参照端点。少了它，significance.py 里的退化效应检验会全部为空。
    plan = [("none", 0)]
    for c in names:
        if c == "none":
            continue
        if str(args.level).lower() == "all":
            lv_list = CORRUPTIONS[c]["levels"]
        else:
            lv_list = [float(args.level)]
        for lv in lv_list:
            plan.append((c, _align_level(c, lv)))
    # 干净基线只跑一次，避免重复
    seen, out = set(), []
    for c, lv in plan:
        key = (c, lv)
        if key in seen:
            continue
        seen.add(key)
        out.append((c, lv))
    return out


def _run_one_condition(model, device, cfg, args, corrupt, level):
    """在一个退化条件下评估，并落盘 JSON。"""
    from dpsam.utils.accel import empty_cache

    ds = build_dataset(cfg, args.split)
    if getattr(args, "prep", None):
        # 前置算子：在退化**之前**施加（如 unsharp 高频增强）。
        # datasets 侧见到列表即走 apply_pipeline，顺序 = 列表顺序。
        ops = list(args.prep)
        if corrupt != "none":
            ops.append((corrupt, level))
        ds.corruption = ops
    elif corrupt != "none":
        ds.corruption = (corrupt, level)
    print(f"\n[Eval] {args.model} @ {args.dataset}/{args.split} n={len(ds)} "
          f"| 退化={corrupt}={level} | 分辨率={cfg.sam.image_size}")

    loader = build_loader(ds, args.batch_size, device, shuffle=False,
                          num_workers=cfg.data.num_workers, collate_fn=collate_fn)

    strength = _measure_strength(ds, corrupt, level, args.probe_n)
    t0 = time.time()
    metrics = evaluate(model, loader, cfg,
                       class_names=CLASS_NAMES.get(args.dataset),
                       device=device, save_vis=False,
                       max_detail_samples=(None if args.detail_limit < 0
                                           else args.detail_limit),
                       per_image=args.per_image)
    elapsed = time.time() - t0

    print(format_metrics(metrics, CLASS_NAMES.get(args.dataset)))
    if strength.get("PSNR") is not None:
        print(f"  退化强度：PSNR {strength['PSNR']} dB | SNR {strength['SNR']} dB | "
              f"SSIM {strength['SSIM']}")

    per_image = metrics.pop("per_image", None)
    record = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "n_samples": len(ds),
        "image_size": cfg.sam.image_size,
        "corruption": corrupt,
        "level": level,
        "ckpt": args.ckpt,
        "batch_size": args.batch_size,
        "corruption_strength": strength,
        "eval_seconds": round(elapsed, 2),
        "peak_memory_mb": round(peak_memory_mb(device), 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
    }
    if per_image is not None:
        record["per_image"] = per_image

    tag = corrupt if corrupt != "none" else "clean"
    if getattr(args, "prep", None):
        # 必须换目录名，否则会覆盖掉无前置算子的既有结果
        tag = f"{args.prep_tag}_{tag}"
    out_dir = os.path.join(args.save_dir, f"{tag}_{level}")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{args.dataset}_{args.model}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"  → {out}")

    del loader
    empty_cache(device)


def _default_classes(dataset):
    return {"NEU-Seg": 4, "Magnetic-Tile": 6, "GC10-DET": 11}.get(dataset, 4)


if __name__ == "__main__":
    sys.exit(main())
