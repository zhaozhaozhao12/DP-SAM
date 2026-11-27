# -*- coding: utf-8 -*-
"""
论文实验统一执行器
=============================================================================
一套脚本同时覆盖三类任务，保证「同一训练协议」：
    1. 基线对比（unet / fcn_r50 / deeplabv3_r50 / deeplabv3_mbv3 /
                 lraspp_mbv3 / segformer_b0）
    2. DP-SAM 消融变体（--variant A~F / L1~L6，取 configs.default.ablation_variant）
    3. 仅评估（--eval-only --ckpt ... --split val|test [--tta]）

统一协议要点（论文 4.1 节“实验设置”）：
    · 数据划分、增强、分辨率完全一致（256×256，随机翻转/旋转/亮度对比/噪声）
    · 优化完全一致：AdamW + 余弦退火 + warmup，AMP fp16，梯度裁剪 1.0
    · 损失函数完全一致：Focal(λ=1) + Dice(λ=1) + Boundary(λ=0.5)
      + Tversky(λ=0.3) + Label Smoothing(0.05)，CE 部分输出顺序与权重一致
    · 每个实验按验证集 mIoU 保存最佳权重，训练结束后在**测试集**上
      同时报告无 TTA 与 TTA 两套指标，避免“调参在验证集上”的乐观偏差

用法：
    python tools/paper/run_generic.py --model deeplabv3_r50 --dataset NEU-Seg ^
        --epochs 12 --out outputs/paper/E2_baseline/deeplabv3_r50
    python tools/paper/run_generic.py --model dpsam --variant F --dataset NEU-Seg ^
        --epochs 8 --out outputs/paper/E3_ablation/F
    python tools/paper/run_generic.py --model dpsam --eval-only ^
        --ckpt outputs/phase2_tversky/best.pth --split test --tta
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from configs.default import build_config                       # noqa: E402
from dpsam.data.datasets import build_dataset, collate_fn      # noqa: E402
from dpsam.engine.evaluator import evaluate                    # noqa: E402
from dpsam.engine.trainer import Trainer                       # noqa: E402
from dpsam.utils.accel import build_loader, select_device, to_channels_last  # noqa: E402
from dpsam.utils.checkpoint import load_checkpoint             # noqa: E402

from baseline_models import build_baseline                     # noqa: E402

DATASETS = {
    "NEU-Seg": {"num_classes": 4,
                "names": ["背景", "夹杂", "补丁", "划痕"]},
    "Magnetic-Tile": {"num_classes": 6,
                      "names": ["背景", "气孔", "断裂", "裂纹", "磨损", "研磨不均"]},
    "GC10-DET": {"num_classes": 11,
                 "names": ["背景", "折痕", "月牙弯", "夹杂物", "油斑", "冲孔",
                           "轧痕", "丝斑", "腰折", "水斑", "焊接线"]},
}

# ---- 统一训练协议（论文 4.1）----
PROTOCOL = {
    "sam.image_size": 256,
    "sam.checkpoint": "weights/sam_vit_b_01ec64.pth",
    # 数据增强
    "data.hflip": 0.5,
    "data.vflip": 0.5,
    "data.rot_degree": 15.0,
    "data.brightness": 0.2,
    "data.contrast": 0.2,
    "data.gauss_noise_std": 0.02,
    "data.gauss_noise_prob": 0.5,
    "data.num_workers": 0,
    # LoRA（DP-SAM 默认；基线模型忽略）
    "lora.target_modules": ("q", "v"),
    "lora.r_max": 16,
    "lora.r_min": 4,
    "lora.depth_decay": True,
    "lora.dropout": 0.0,
    # 损失
    "loss.lam_focal": 1.0,
    "loss.lam_dice": 1.0,
    "loss.lam_boundary": 0.5,
    "loss.lam_dpg": 0.5,
    "loss.label_smoothing": 0.05,
    "loss.use_tversky": True,
    "loss.lam_tversky": 0.3,
    "loss.tversky_alpha": 0.3,
    "loss.tversky_beta": 0.7,
    # 优化
    "train.lr": 5e-4,
    "train.weight_decay": 1e-4,
    "train.warmup_epochs": 2,
    "train.min_lr": 1e-6,
    "train.accum_steps": 1,
    "train.use_ema": False,
    "train.val_interval": 1,
    "train.grad_clip": 1.0,
    "train.amp": True,
}


def build_cfg(args, dataset=None):
    ds = dataset or args.dataset
    ov = dict(PROTOCOL)
    ov.update({
        "data.dataset": ds,
        "data.root": os.path.join("data", ds),
        "data.num_classes": DATASETS[ds]["num_classes"],
        "sam.image_size": args.image_size,
        "train.epochs": args.epochs,
        "train.batch_size": args.batch_size,
        "train.lr": args.lr,
        "train.seed": args.seed,
        "train.save_dir": args.out,
    })
    if args.variant:
        from configs.default import ablation_variant
        ov.update(ablation_variant(args.variant))
    if args.overrides:
        ov.update(args.overrides)
    if args.smoke:
        ov["data.fewshot_ratio"] = 0.06
        ov["train.epochs"] = 1
    return build_config(**ov), ov


def build_model(args, cfg):
    if args.model == "dpsam":
        from dpsam.models.dp_sam import build_dp_sam
        model = build_dp_sam(cfg, num_classes=cfg.data.num_classes)
    else:
        model = build_baseline(args.model, num_classes=cfg.data.num_classes,
                               in_channels=1, pretrained=not args.no_pretrained)
    return model


def evaluate_split(model, loader, cfg, names, device, split, tta=False, amp=True):
    m = evaluate(model, loader, cfg, class_names=names, device=device,
                 tta=tta, amp=amp)
    return {k: (round(v, 4) if isinstance(v, float) else
                ([round(x, 4) for x in v] if isinstance(v, list) else v))
            for k, v in m.items()}


def make_split_loader(cfg, split, batch_size, device):
    ds = build_dataset(cfg, split)
    return build_loader(ds, batch_size, device, shuffle=False,
                        num_workers=cfg.data.num_workers, collate_fn=collate_fn), len(ds)


def main():
    ap = argparse.ArgumentParser("论文实验统一执行器")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--variant", type=str, default="", help="DP-SAM 消融变体 A~F/L1~L6")
    ap.add_argument("--dataset", type=str, default="NEU-Seg", choices=list(DATASETS))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="冒烟测试：6% 数据 1 轮")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--no-test-eval", action="store_true")
    ap.add_argument("--no-amp", action="store_true", help="关闭 AMP（基线默认已关闭）")
    ap.add_argument("--overrides", type=str, default="",
                    help="k1=v1,k2=v2 形式的额外配置覆盖")
    args = ap.parse_args()

    ov_extra = {}
    if args.overrides:
        for item in args.overrides.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                try:
                    v = eval(v) if v.startswith(("(", "[", "True", "False", "{")) else v
                except Exception:
                    pass
                if isinstance(v, str):
                    # 数值字符串转数值：整数串转 int（num_classes / patience 等必须是 int，
                    # 否则 nn.Embedding(2.0, dim) 会报 empty() invalid arguments），
                    # 其余（如 "0.05"、"1e-4"）转 float。
                    try:
                        v = int(v) if v.lstrip("+-").isdigit() else float(v)
                    except ValueError:
                        pass
                ov_extra[k] = v
    args.overrides = ov_extra

    cfg, ov = build_cfg(args)
    names = DATASETS[args.dataset]["names"]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "overrides": {k: str(v) for k, v in ov.items()}},
                  f, ensure_ascii=False, indent=2)

    device = select_device(cfg.train.device)
    model = build_model(args, cfg)

    ckpt = args.ckpt
    if args.eval_only:
        assert ckpt and os.path.isfile(ckpt), "--eval-only 需要有效 --ckpt"
    if ckpt and os.path.isfile(ckpt):
        try:
            info = load_checkpoint(ckpt, model, map_location="cpu", strict=False)
            print(f"[CKPT] 载入 {ckpt} (epoch {info.get('epoch', '?')})")
        except Exception as e:
            print(f"[CKPT] 载入失败（{str(e).splitlines()[0]}），改用 shape 过滤加载")
            print("[CKPT] 说明：跨域热启动时类别相关的头参数形状不匹配属预期，会被跳过")
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            sd = sd.get("model", sd.get("state_dict", sd))
            own = model.state_dict()
            sd = {k: v for k, v in sd.items()
                  if k in own and own[k].shape == v.shape}
            model.load_state_dict(sd, strict=False)
            print(f"[CKPT] shape 过滤后载入 {len(sd)} / {len(own)} 个张量"
                  f"（跳过 {len(own) - len(sd)}，多为类别相关的头参数）")
    model.to(device)
    to_channels_last(model, device)

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {args.model}{'-'+args.variant if args.variant else ''} | "
          f"总参数 {n_params/1e6:.2f} M | 可训练 {n_train/1e6:.2f} M "
          f"({n_train/max(n_params,1)*100:.2f}%)")

    is_dpsam = (args.model == "dpsam")
    # 基线模型（含自实现的 SegFormer）在 AMP 下存在 dtype 传播问题，统一用 fp32；
    # DP-SAM 保持已验证的 fp16 协议。
    # 自实现的 SegFormer 含 LayerNorm，PyTorch autocast 下存在 dtype 传播问题 → fp32；
    # 其余模型（含 DP-SAM）启用 fp16 以节省显存并保持高吞吐。
    no_amp_models = {"segformer_b0"}
    use_amp = (not args.no_amp) and (args.model not in no_amp_models)
    cfg.train.amp = bool(use_amp)
    ov["train.amp"] = bool(use_amp)
    print(f"[AMP] {'fp16' if use_amp else 'fp32（LayerNorm 模型降级）'}")
    result = {"model": args.model, "variant": args.variant or None,
              "amp": bool(use_amp),
              "dataset": args.dataset, "seed": args.seed,
              "epochs": args.epochs, "batch_size": args.batch_size,
              "image_size": args.image_size, "lr": args.lr,
              "ckpt": ckpt or None,
              "params_M": round(n_params / 1e6, 3),
              "trainable_M": round(n_train / 1e6, 3),
              "trainable_pct": round(n_train / max(n_params, 1) * 100, 3)}

    if not args.eval_only:
        train_loader, val_loader = None, None
        from tools._common import make_loaders  # 复用官方 DataLoader 构造
        train_loader, val_loader = make_loaders(cfg)
        trainer = Trainer(model, cfg, class_names=names, device=device)
        t0 = time.time()
        trainer.fit(train_loader, val_loader)
        result["train_seconds"] = round(time.time() - t0, 1)
        result["best_val_mIoU"] = round(trainer.best_miou, 2)
        result["history"] = trainer.history
        best_path = os.path.join(args.out, "best.pth")
        if os.path.isfile(best_path):
            try:
                load_checkpoint(best_path, model, map_location="cpu", strict=False)
                print(f"[CKPT] 恢复最佳权重用于测试集评估：{best_path}")
            except Exception as e:
                print(f"[CKPT] 恢复最佳权重失败：{e}")
        model.to(device)
        to_channels_last(model, device)

    # ---- 评估：val + test（无 TTA / TTA）----
    if getattr(args, "no_test_eval", False):
        splits = []
    else:
        splits = [("val", False), ("test", False), ("test", True)]
        if args.eval_only:
            splits = [(args.split, False)] + ([(args.split, True)] if args.tta else [])

    for split, tta in splits:
        loader, n = make_split_loader(cfg, split, cfg.eval.batch_size, device)
        t0 = time.time()
        m = evaluate_split(model, loader, cfg, names, device, split,
                           tta=tta, amp=bool(use_amp))
        key = f"{split}{'_tta' if tta else ''}"
        result[key] = m
        result[f"{key}_seconds"] = round(time.time() - t0, 1)
        result[f"{key}_n"] = n
        tag = "TTA" if tta else "raw"
        print(f"[Eval] {split:<4s} {tag:<3s} n={n:<4d} mIoU={m.get('mIoU', -1):.2f} "
              f"Dice={m.get('Dice', -1):.2f} mPA={m.get('mPA', -1):.2f} "
              f"HD95={m.get('HD95', -1):.2f}")

    with open(os.path.join(args.out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[Done] {args.out}")


if __name__ == "__main__":
    main()
