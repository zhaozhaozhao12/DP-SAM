# -*- coding: utf-8 -*-
"""
全参数端到端微调（实验 A1）显存探针
=============================================================================
用途：在真正开训前，确认「SAM ViT-B 编码器解冻 + batch 8 + AMP fp16」
      能否在 8 GB 显存上跑完 forward/backward/optimizer.step。

三种模式对比：
    mode_ft8    全参微调 batch 8（首选）
    mode_ft4    全参微调 batch 4 + accum 2（退化方案，等效 batch 仍为 8）
    mode_ft8gc  全参微调 batch 8 + 梯度检查点（显存兜底，代价约 +30% 时间）

用法：
    python tools/paper/probe_full_ft_memory.py [--batch-size 8] [--mode all]
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from configs.default import build_config  # noqa: E402
from dpsam.engine.trainer import Trainer  # noqa: E402
from dpsam.models.dp_sam import build_dp_sam  # noqa: E402
from dpsam.utils.accel import select_device, to_channels_last  # noqa: E402


def make_cfg(batch_size, image_size=256, grad_ckpt=False, accum=1):
    cfg = build_config(**{
        "sam.image_size": image_size,
        "sam.checkpoint": "weights/sam_vit_b_01ec64.pth",
        "data.dataset": "NEU-Seg",
        "data.root": os.path.join("data", "NEU-Seg"),
        "data.num_classes": 4,
        "data.num_workers": 0,
        "lora.enabled": False,          # A1 关键：不用 LoRA
        "train.train_encoder": True,    # A1 关键：解冻编码器
        "train.train_lora": False,
        "train.batch_size": batch_size,
        "train.accum_steps": accum,
        "train.grad_checkpoint": grad_ckpt,
        "train.amp": True,
        "train.epochs": 1,
        "train.lr": 1e-5,
        "train.weight_decay": 1e-4,
        "train.warmup_epochs": 0,
        "train.seed": 42,
        "train.save_dir": "outputs/_probe",
        "train.use_ema": False,
        "loss.lam_boundary": 0.5,
        "loss.lam_dpg": 0.5,
        "loss.use_tversky": True,
        "loss.lam_tversky": 0.3,
        "loss.label_smoothing": 0.05,
    })
    return cfg


def probe(mode, batch_size, accum, grad_ckpt, steps=3, image_size=256):
    print("=" * 74)
    print(f"[MODE] {mode}  batch={batch_size} accum={accum} grad_ckpt={grad_ckpt}")
    print("=" * 74)
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        cfg = make_cfg(batch_size, image_size, grad_ckpt, accum)
        device = select_device("cuda")
        model = build_dp_sam(cfg, num_classes=cfg.data.num_classes)
        model.to(device)
        to_channels_last(model, device)

        n_total = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Model] 总参数 {n_total/1e6:.2f} M | 可训练 {n_train/1e6:.2f} M "
              f"({n_train/n_total*100:.2f}%)")

        trainer = Trainer(model, cfg, class_names=None, device=device)
        model.train()

        # 构造与真实输入同形状的伪数据（256×256 单通道工业灰度图）
        x = torch.randn(batch_size, 1, image_size, image_size, device=device)
        y = torch.randint(0, 4, (batch_size, image_size, image_size), device=device)

        autocast_dtype = torch.float16
        for s in range(steps):
            optimizer = trainer.optimizer
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                out = model(x, target_size=y.shape[-2:])
                losses = trainer.criterion(out["logits"], y, out.get("saliency"))
                loss = losses["total"] if isinstance(losses, dict) else losses
            trainer.scaler.scale(loss).backward()
            trainer.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            trainer.scaler.step(optimizer)
            trainer.scaler.update()
            peak = torch.cuda.max_memory_allocated() / 1024 ** 2
            print(f"  step {s+1}/{steps} loss={loss.item():.4f} "
                  f"显存峰值={peak:.0f} MB")

        peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
        print(f"[OK] {mode} 可运行 | 分配峰值 {peak:.0f} MB | "
              f"预留 {reserved:.0f} MB | 显卡总容量 {total:.0f} MB | "
              f"余量 {total-reserved:.0f} MB")
        del model, trainer, x, y
        torch.cuda.empty_cache()
        return True, peak
    except RuntimeError as e:
        msg = str(e)
        print(f"[FAIL] {mode} 爆显存或异常：{msg.splitlines()[0]}")
        torch.cuda.empty_cache()
        return False, -1.0


def main():
    ap = argparse.ArgumentParser("全参微调显存探针")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--mode", type=str, default="all",
                    choices=["all", "ft8", "ft4", "ft8gc"])
    args = ap.parse_args()

    print(f"[GPU] {torch.cuda.get_device_name(0)} | "
          f"{torch.cuda.get_device_properties(0).total_memory/1024**2:.0f} MB")

    plan = []
    if args.mode in ("all", "ft8"):
        plan.append(("ft8  全参 batch8", 8, 1, False))
    if args.mode in ("all", "ft4"):
        plan.append(("ft4  全参 batch4+accum2", 4, 2, False))
    if args.mode in ("all", "ft8gc"):
        plan.append(("ft8gc 全参 batch8+检查点", 8, 1, True))

    results = []
    for mode, bs, accum, gc in plan:
        ok, peak = probe(mode, bs, accum, gc,
                         steps=args.steps, image_size=args.image_size)
        results.append((mode, ok, peak))
        time.sleep(1)

    print("\n" + "=" * 74)
    print("汇总")
    print("=" * 74)
    for mode, ok, peak in results:
        status = f"可行（峰值 {peak:.0f} MB）" if ok else "不可行"
        print(f"  {mode:<26s} {status}")


if __name__ == "__main__":
    main()
