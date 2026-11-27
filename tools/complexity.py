# -*- coding: utf-8 -*-
"""
复杂度与参数效率统计（论文表 8 与 2.7 节）
=============================================================================
输出：总参数量、可训练参数量及其占比、FLOPs、推理帧率，
并单独报告“仅 LoRA 分支”的参数占比，便于核对论文 2.7 的参数效率分析。

用法：
    python tools/complexity.py --sam-ckpt weights/sam_vit_b_01ec64.pth --image-size 1024
"""

import argparse
import json
import os

import torch

from _common import add_common_args, make_config, make_model, parse_overrides  # noqa: E402
from dpsam.utils.misc import (count_flops, count_parameters,  # noqa: E402
                              format_params, measure_fps)


def report(model, cfg, device, image_size, repeat=10):
    total, trainable, ratio = count_parameters(model)

    # 仅统计编码器中的 LoRA 分支
    lora_n = sum(p.numel() for n, p in model.image_encoder.named_parameters()
                 if "lora" in n and p.requires_grad)
    enc_n = sum(p.numel() for p in model.image_encoder.parameters())

    model.eval()
    x = torch.randn(1, 1, image_size, image_size, device=device)
    with torch.no_grad():
        model(x)

    rows = [
        ("总参数量", format_params(total)),
        ("可训练参数量", format_params(trainable)),
        ("可训练占比", f"{ratio:.2f} %"),
        ("编码器（冻结）参数量", format_params(enc_n)),
        ("其中 LoRA 分支", format_params(lora_n)),
        ("LoRA / 编码器占比", f"{100.0 * lora_n / max(enc_n, 1):.3f} %"),
    ]
    flops = count_flops(model, (1, 1, image_size, image_size), device=str(device))
    rows.append(("FLOPs", f"{flops / 1e9:.2f} G"))
    if str(device) != "cpu" or image_size <= 512:
        fps = measure_fps(model, (1, 1, image_size, image_size),
                          device=str(device), warmup=3, repeat=repeat)
        rows.append(("FPS", f"{fps:.2f}"))

    print("\n========== 模型复杂度（论文表 8） ==========")
    for k, v in rows:
        print(f"  {k:<22s} {v}")
    return dict(rows)


def main():
    p = argparse.ArgumentParser("DP-SAM 复杂度统计")
    add_common_args(p)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--save", type=str, default="")
    args, unknown = p.parse_known_args()

    cfg = make_config(args, parse_overrides(unknown))
    model, device = make_model(cfg, ckpt=args.ckpt)
    res = report(model, cfg, device, args.image_size, repeat=args.repeat)

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
