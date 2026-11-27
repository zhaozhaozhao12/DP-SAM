# -*- coding: utf-8 -*-
"""
吞吐/显存基准测试（tools/benchmark.py）
=============================================================================
在实际训练之前，用数据回答两个问题：
    1. 当前 GPU 能跑多大的「分辨率 × 批大小」而不爆显存？
    2. 哪种组合的吞吐（images/s）最高？

背景：显存被占满时，PyTorch 会频繁触发 cudaMalloc / 缓存回收甚至显存交换，
吞吐会断崖式下降 —— 此时「更大的 batch」反而不如「稍小的 batch」快。
因此超参不应凭经验拍定，而应先测再选。

用法：
    python tools/benchmark.py --sam-ckpt weights/sam_vit_b_01ec64.pth \
                              --sizes 256 512 1024 --batch-sizes 2 4 8
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from _common import add_common_args, make_config, parse_overrides  # noqa: E402
from dpsam.utils.accel import (empty_cache, memory_summary,  # noqa: E402
                               peak_memory_mb, recommended_amp_dtype,
                               reset_peak_memory, select_device,
                               setup_acceleration, to_channels_last)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(model, device, batch_size, image_size, num_classes,
            iters=8, warmup=3, train=True, amp=True):
    """
    测量单组配置下的吞吐与显存峰值。

    Args:
        train: True 测「前向+反向+更新」，False 只测推理
    Returns:
        dict；若显存不足则 {'oom': True}
    """
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4)
    amp_dtype = recommended_amp_dtype(device)
    use_amp = amp and device.type in ("cuda", "cpu")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    x = torch.randn(batch_size, 1, image_size, image_size, device=device)
    y = torch.randint(0, num_classes, (batch_size, image_size, image_size),
                      device=device)
    if device.type == "cuda":
        x = x.to(memory_format=torch.channels_last)

    def one_step():
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            out = model(x, target_size=(image_size, image_size))
            loss = torch.nn.functional.cross_entropy(
                out["logits"].float(), y, ignore_index=255)
        if not train:
            return
        opt.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

    # ---- 预热：让 cuDNN 完成算法搜索、让显存分配器稳定下来 ----
    try:
        for _ in range(warmup):
            one_step()
        _sync(device)
        reset_peak_memory(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            one_step()
        _sync(device)
        dt = (time.perf_counter() - t0) / iters
    except torch.cuda.OutOfMemoryError:
        empty_cache(device)
        return {"oom": True}

    peak = peak_memory_mb(device)
    empty_cache(device)
    return {
        "oom": False,
        "sec_per_iter": round(dt, 4),
        "images_per_sec": round(batch_size / dt, 2),
        "peak_mem_mb": round(peak, 1),
    }


def main():
    p = argparse.ArgumentParser("DP-SAM 吞吐/显存基准")
    add_common_args(p)
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--no-train", action="store_true", help="只测推理吞吐")
    p.add_argument("--save", type=str, default="", help="结果 JSON 保存路径")
    args, unknown = p.parse_known_args()

    device = select_device(args.device)
    setup_acceleration(device, verbose=True)
    train = not args.no_train
    print(f"[Bench] 模式：{'训练（前向+反向）' if train else '推理（仅前向）'}\n")

    rows = []
    for size in args.sizes:
        # 模型的 SAM 位置编码与分辨率绑定，换分辨率需重建模型
        args.image_size = size
        cfg = make_config(args, parse_overrides(unknown))
        try:
            from _common import make_model
            model, device = make_model(cfg, device=device)
        except torch.cuda.OutOfMemoryError:
            empty_cache(device)
            print(f"size={size}: 模型构建即 OOM，跳过")
            continue

        for bs in args.batch_sizes:
            r = measure(model, device, bs, size, cfg.data.num_classes,
                        iters=args.iters, train=train)
            row = {"image_size": size, "batch_size": bs, **r}
            if r.get("oom"):
                print(f"  size={size:5d} batch={bs:3d}  ->  OOM（显存不足）")
            else:
                print(f"  size={size:5d} batch={bs:3d}  ->  "
                      f"{r['images_per_sec']:7.2f} img/s  "
                      f"{r['sec_per_iter']:.3f} s/iter  "
                      f"峰值 {r['peak_mem_mb']:.0f} MB")
            rows.append(row)
        del model
        empty_cache(device)

    # ---- 汇总：给出吞吐最高的可行组合 ----
    ok = [r for r in rows if not r.get("oom")]
    print("\n========== 基准汇总 ==========")
    print(f"{'分辨率':>8} {'批大小':>8} {'img/s':>10} {'峰值显存(MB)':>14}")
    for r in ok:
        print(f"{r['image_size']:>8} {r['batch_size']:>8} "
              f"{r['images_per_sec']:>10.2f} {r['peak_mem_mb']:>14.0f}")
    if ok:
        best = max(ok, key=lambda r: r["images_per_sec"])
        print(f"\n[建议] 吞吐最高的组合：分辨率 {best['image_size']}、"
              f"批大小 {best['batch_size']}（{best['images_per_sec']:.2f} img/s，"
              f"峰值 {best['peak_mem_mb']:.0f} MB）")
    print(f"[显存] {memory_summary(device)}")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump({"device": str(device), "train_mode": train, "rows": rows},
                      f, ensure_ascii=False, indent=2)
        print(f"[Bench] 结果已保存到 {args.save}")


if __name__ == "__main__":
    main()
