# -*- coding: utf-8 -*-
"""诊断：只训 HFB 时 optimizer.step() 到底有没有执行。

现象：跑满 4 个 epoch，gamma/mix/conv 与初始化完全一致，
且注册在 optimizer 上的 step hook 一次都没触发（hfb_trace 为空）。
这意味着 GradScaler 因检测到 inf/nan 而持续跳过了更新。

本脚本用**真实的 Trainer.train_step** 跑若干步，逐步打印
loss 是否有限、梯度是否有限、scaler 缩放因子、参数是否真的变化。
"""

import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch                                            # noqa: E402

from _common import make_config, make_loaders, make_model  # noqa: E402
from dpsam.engine.trainer import Trainer                # noqa: E402
from train_hfb import _load_run_overrides               # noqa: E402

CKPT = "outputs/paper/E2_baseline/dpsam/best.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    a = argparse.Namespace(
        dataset="NEU-Seg", data_root=None,
        sam_ckpt="weights/sam_vit_b_01ec64.pth",
        image_size=256, num_classes=None, lite=False, seed=42,
        output="outputs/_diag_amp", device=args.device, variant="",
        ckpt=CKPT, num_workers=0)

    ov = _load_run_overrides(CKPT)
    ov.pop("train.save_dir", None)
    ov.update({
        "hfb.enabled": True, "hfb.gamma_init": 1.0,
        "train.train_hfb": True, "train.train_input_adapter": False,
        "train.train_lora": False, "train.train_dpg": False,
        "train.train_prompt_encoder": False, "train.train_decoder": False,
        "train.train_encoder": False, "train.use_ema": False,
        "train.amp": bool(args.amp),
    })
    cfg = make_config(a, ov)
    cfg.train.lr = args.lr
    cfg.train.batch_size = 4

    model, device = make_model(cfg, ckpt=CKPT)
    trainer = Trainer(model, cfg, device=device)

    hfb = model.input_adapter.hfb
    n_step = {"k": 0}

    def _hook(opt, *aa, **kw):
        n_step["k"] += 1

    trainer.optimizer.register_step_post_hook(_hook)
    print(f"\nuse_amp={trainer.use_amp}  amp_dtype={trainer.amp_dtype}  "
          f"lr={args.lr}")

    tl, _ = make_loaders(cfg, num_workers=0)
    prev = float(hfb.gamma)
    for i, batch in enumerate(tl):
        if i >= args.steps:
            break
        losses = trainer.train_step(batch, do_step=True)
        with torch.no_grad():
            g = hfb.gamma
            grad = hfb.gamma.grad
            gfin = bool(torch.isfinite(g).all()) if grad is not None else None
            gmax = float(grad.abs().max()) if grad is not None else None
        tot = float(losses["total"])
        scale = trainer.scaler.get_scale() if trainer.use_amp else None
        print(f"step {i}: loss={tot:.4f} finite={torch.isfinite(torch.tensor(tot)).item()} | "
              f"grad_max={gmax} finite={gfin} | "
              f"scaler_scale={scale} | gamma={float(g):.6f} | "
              f"step_calls={n_step['k']}")

    print(f"\noptimizer.step 实际执行次数 = {n_step['k']} / {args.steps}")
    print(f"gamma: {prev:.6f} → {float(hfb.gamma):.6f}")
    if n_step["k"] == 0:
        print("结论：step 被全部跳过——GradScaler 检测到 inf/nan 梯度。")
        print("      修复：对该实验关闭 AMP（14 个参数用不到半精度的收益）。")
    else:
        print("结论：step 正常执行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
