# -*- coding: utf-8 -*-
"""
I-0 效率基线：7 个主对比模型的参数量 / FLOPs / 推理速度 / 显存峰值
=============================================================================
论文 limitation (iii) 承认「未测 latency」。本脚本用统一输入尺寸
（256×256，与 §4.4 的训练分辨率一致）在同一张卡上同批测定，让效率数字
与精度数字出自同一套协议。

口径说明
-----------------------------------------------------------------------------
· **总参数量**：全部参数，含冻结的 SAM 编码器。DP-SAM 的「可训练参数量」
  单列，因为它冻结了 86.99 M 的编码器。
· **FLOPs**：thop 统计的乘加次数 ×2（MACs → FLOPs），batch=1、256×256。
  不同实现的统计口径有差异，本表内部可比，跨论文比较需谨慎。
· **FPS / 时延**：batch=1、warmup 10 次、repeat 50 次，取平均。含前向全部
  计算（SAM 编码器 + 提示生成 + 解码器）。
· **显存峰值**：同一次 FPS 测量期间的 torch.cuda.max_memory_allocated。
· **batch=8 吞吐**：产线常见的批处理情形，单列。

用法：
    python tools/efficiency_table.py --sam-ckpt weights/sam_vit_b_01ec64.pth \
        --image-size 256 --out outputs/paper/efficiency
"""

import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from _common import (add_common_args, make_config, make_model,  # noqa: E402
                     parse_overrides, _cast)
from dpsam.utils.accel import empty_cache, select_device  # noqa: E402
from dpsam.utils.checkpoint import load_checkpoint  # noqa: E402

ALL_MODELS = ["dpsam", "deeplabv3_r50", "unet", "fcn_r50",
              "segformer_b0", "deeplabv3_mbv3", "lraspp_mbv3"]

LABEL = {"dpsam": "DP-SAM", "deeplabv3_r50": "DeepLabV3-R50", "unet": "U-Net",
         "fcn_r50": "FCN-8s-R50", "segformer_b0": "SegFormer-B0",
         "deeplabv3_mbv3": "DeepLabV3-MBV3", "lraspp_mbv3": "LRASPP-MBV3"}

# E2_baseline 主对比的检查点根（与论文 Table 6 一致）
CKPT_ROOT = "outputs/paper/E2_baseline"


def _run_overrides(ckpt_path):
    """
    取回训练时 run_config.json 里的 overrides。

    对 DP-SAM 不可省略：检查点里 LoRA 各层秩由训练时的
    ``lora.r_max / r_min / depth_decay`` 决定（E2 主对比用 16→4），
    用默认配置重建会得到 r_max=32 的结构，参数量与 FLOPs 都不再是论文的
    那个模型。run_config.json 的值是字符串，需要走 _cast 还原类型。
    """
    d = os.path.dirname(os.path.abspath(ckpt_path))
    rc = os.path.join(d, "run_config.json")
    if not os.path.isfile(rc):
        return {}
    try:
        with open(rc, "r", encoding="utf-8") as f:
            cfg_json = json.load(f)
        ov = dict(cfg_json.get("overrides", {}) or {})
        return {k: _cast(v) for k, v in ov.items()}
    except Exception as e:
        print(f"  [WARN] 读取 {rc} 失败（{e}）")
        return {}


def default_ckpt(model_name):
    """模型 → E2_baseline 下的训练检查点；不存在则返回 None。"""
    p = os.path.join(CKPT_ROOT, model_name, "best.pth")
    return p if os.path.isfile(p) else None


def build(model_name, cfg, device, ckpt):
    """
    构造模型并加载训练权重。

    注意 ``make_model(..., ckpt=)`` 要的是**训练检查点**（dict 里含
    ``"model"`` 键），不是官方 SAM 权重——后者由 ``cfg.sam.checkpoint``
    在 build_dp_sam 内部加载。把两者弄混会触发 ``KeyError: 'model'``。
    """
    if model_name == "dpsam":
        m, device = make_model(cfg, device=device, ckpt=ckpt)
        return m, device
    from tools.paper.baseline_models import build_baseline
    net = build_baseline(model_name, num_classes=cfg.data.num_classes,
                         in_channels=1, pretrained=False, verbose=False)
    if ckpt and os.path.isfile(ckpt):
        load_checkpoint(ckpt, net, map_location="cpu", strict=False)
    net.to(device)
    return net, device


@torch.no_grad()
def measure(model, device, image_size, warmup=10, repeat=50):
    model.eval()
    x = torch.randn(1, 1, image_size, image_size, device=device)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize() if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(repeat):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / repeat

    # 批处理吞吐
    xb = torch.randn(8, 1, image_size, image_size, device=device)
    for _ in range(3):
        model(xb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(10):
        model(xb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dtb = (time.perf_counter() - t1) / 10

    peak = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else None
    return {"latency_ms": 1000.0 * dt, "fps": 1.0 / max(dt, 1e-9),
            "latency_ms_b8": 1000.0 * dtb, "throughput_b8": 8.0 / max(dtb, 1e-9),
            "peak_mem_mb": round(peak, 1) if peak else None}


def flops_of(model, image_size, device):
    try:
        from thop import profile
        x = torch.randn(1, 1, image_size, image_size, device=device)
        macs, params = profile(model, inputs=(x,), verbose=False)
        return 2.0 * macs
    except Exception as e:
        print(f"  [WARN] thop 失败（{e}）")
        return None


def main():
    ap = argparse.ArgumentParser("效率基线（I-0）")
    add_common_args(ap)
    ap.add_argument("--model", type=str, default="dpsam",
                    help="make_config 需要该键；逐个模型的具体值在循环内覆盖")
    ap.add_argument("--models", type=str, default=",".join(ALL_MODELS))
    ap.add_argument("--out-dir", type=str, default="outputs/paper/efficiency")
    ap.add_argument("--n-classes", type=int, default=4)
    args, unknown = ap.parse_known_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    image_size = args.image_size or 256

    rows = []
    cli_ov = parse_overrides(unknown)
    for m in models:
        ckpt = args.ckpt if (m == "dpsam" and args.ckpt) else default_ckpt(m)
        # 配置优先级：命令行 overrides > 训练时 run_config.json > 代码默认值
        run_ov = _run_overrides(ckpt) if ckpt else {}
        a = argparse.Namespace(**vars(args))
        a.dataset = args.dataset
        a.model = m                       # make_model 需要 cfg.model == "dpsam"
        cfg = make_config(a, {**run_ov, **cli_ov})
        cfg.sam.image_size = image_size
        cfg.data.num_classes = args.n_classes or 4
        device = select_device(cfg.train.device)

        if ckpt is None:
            print(f"  [WARN] {m} 未找到训练检查点，将用随机初始化权重"
                  f"（参数量/速度不受影响，但请确认口径）")
        try:
            net, device = build(m, cfg, device, ckpt)
        except Exception as e:
            print(f"[SKIP] {m}：构造失败 {e!r}")
            continue

        total = sum(p.numel() for p in net.parameters())
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        fl = flops_of(net, image_size, device)
        tm = measure(net, device, image_size)

        row = {"model": m, "label": LABEL.get(m, m),
               "params_M": round(total / 1e6, 2),
               "trainable_M": round(trainable / 1e6, 2),
               "trainable_pct": round(100.0 * trainable / max(total, 1), 2),
               "GFLOPs": round(fl / 1e9, 2) if fl else None,
               **{k: (round(v, 2) if isinstance(v, float) else v)
                  for k, v in tm.items()}}
        rows.append(row)
        print(f"[OK] {m:16s} 参 {row['params_M']:>7.2f} M | "
              f"可训练 {row['trainable_M']:>6.2f} M ({row['trainable_pct']:>5.2f}%) | "
              f"GFLOPs {str(row['GFLOPs']):>7s} | "
              f"{row['latency_ms']:>6.2f} ms | {row['fps']:>6.1f} FPS | "
              f"峰值 {str(row['peak_mem_mb']):>7s} MB")
        del net
        empty_cache(device)

    if not rows:
        print("没有可用的结果")
        return 1

    os.makedirs(args.out_dir, exist_ok=True)
    csvp = os.path.join(args.out_dir, "efficiency.csv")
    with open(csvp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[OK] {csvp}")

    md = [f"# I-0 效率基线（{image_size}×{image_size}，单张 RTX 4070 Laptop 8 GB）", "",
          "batch=1；FPS 为 warmup 10 + repeat 50 的平均；峰值显存为同次测量期间 "
          "`torch.cuda.max_memory_allocated`。", "",
          "| 模型 | 总参数 (M) | 可训练 (M) | 可训练占比 | GFLOPs | "
          "时延 (ms) | FPS | batch=8 吞吐 (img/s) | 峰值显存 (MB) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['label']} | {r['params_M']} | {r['trainable_M']} | "
                  f"{r['trainable_pct']}% | {r['GFLOPs']} | {r['latency_ms']} | "
                  f"{r['fps']} | {r['throughput_b8']} | {r['peak_mem_mb']} |")
    md.append("")
    mdp = os.path.join(args.out_dir, "efficiency_report.md")
    with open(mdp, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[OK] {mdp}")

    jp = os.path.join(args.out_dir, "efficiency.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"[OK] {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
