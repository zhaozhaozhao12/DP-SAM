"""Phase 4: P0 — 夹杂类定向攻击（copy-paste + 过采样 + 损失加权）
Goal: 夹杂类 IoU >= 65%（85% 路径的成立判据），mIoU 冲击 80-82%

Changes vs Phase 2 (78.46%):
  - defect_insert_prob=0.4, 粘贴源定向为含夹杂(class 1)的样本
    （其余高级增强全部关闭：color_jitter/blur/cutout/erode_dilate = 0）
  - WeightedRandomSampler: 含夹杂样本权重 3x
  - lam_tversky 0.3 -> 0.5（新配置项，强化小类召回）
  - lr 3e-4 -> 2e-4, 15 epochs, 从 Phase 2 best.pth 继续
"""
import sys
import os
import json


def main():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from configs.default import build_config
    from dpsam.models.dp_sam import build_dp_sam
    from dpsam.data.datasets import build_dataset
    from dpsam.engine.trainer import Trainer
    from dpsam.engine.evaluator import evaluate

    OUTPUT_DIR = 'outputs/phase4_inclusion'
    PHASE2_CKPT = 'outputs/phase2_tversky/best.pth'
    INCLUSION_WEIGHT = 3.0
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cfg = build_config(**{
        # SAM
        'sam.image_size': 256,
        'sam.checkpoint': 'weights/sam_vit_b_01ec64.pth',

        # Data — Phase 2 基础增强 + 仅启用夹杂定向 copy-paste
        'data.dataset': 'NEU-Seg',
        'data.root': 'data/NEU-Seg',
        'data.num_classes': 4,
        'data.num_workers': 0,
        'data.hflip': 0.5,
        'data.vflip': 0.5,
        'data.rot_degree': 15.0,
        'data.brightness': 0.2,
        'data.contrast': 0.2,
        'data.gauss_noise_std': 0.02,
        'data.gauss_noise_prob': 0.5,
        'data.aug_level': 'advanced',
        'data.color_jitter': 0.0,
        'data.blur_sigma': 0.0,
        'data.cutout_n_holes': 0,
        'data.erode_dilate_prob': 0.0,
        'data.defect_insert_prob': 0.4,
        'data.defect_source_class': 1,

        # LoRA — unchanged
        'lora.target_modules': ('q', 'v'),
        'lora.r_max': 16,
        'lora.r_min': 4,
        'lora.depth_decay': True,
        'lora.dropout': 0.0,

        # Loss — Phase 2 配方 + Tversky 加权
        'loss.lam_focal': 1.0,
        'loss.lam_dice': 1.0,
        'loss.lam_boundary': 0.5,
        'loss.lam_dpg': 0.5,
        'loss.boundary_width': 3,
        'loss.boundary_weight_max': 4.0,
        'loss.dice_eps': 1.0,
        'loss.use_boundary': True,
        'loss.use_tversky': True,
        'loss.tversky_alpha': 0.3,
        'loss.tversky_beta': 0.7,
        'loss.lam_tversky': 0.5,
        'loss.label_smoothing': 0.05,

        # Train
        'train.epochs': 15,
        'train.batch_size': 8,
        'train.accum_steps': 1,
        'train.lr': 2e-4,
        'train.weight_decay': 1e-4,
        'train.warmup_epochs': 1,
        'train.min_lr': 1e-6,
        'train.use_ema': False,
        'train.val_interval': 1,
        'train.grad_clip': 1.0,
        'train.log_interval': 40,
        'train.early_stop_patience': 20,
        'train.save_dir': OUTPUT_DIR,

        # Eval
        'eval.batch_size': 8,
    })

    with open(os.path.join(OUTPUT_DIR, 'config.json'), 'w') as f:
        json.dump(cfg.to_dict(), f, indent=2)

    print("=" * 60)
    print("DP-SAM Phase 4: P0 夹杂类定向攻击 (15 epochs)")
    print("=" * 60)
    print(f"Init from: {PHASE2_CKPT} (mIoU 78.46%, 夹杂 58.79%)")
    print(f"Copy-paste: prob=0.4, 源=含夹杂样本定向")
    print(f"过采样: 含夹杂样本权重 {INCLUSION_WEIGHT}x")
    print(f"lam_tversky: 0.5 (Phase 2 为 0.3)")
    print(f"LR: {cfg.train.lr}, 15 epochs")
    print(f"判据: 夹杂 IoU >= 65% (当前 58.79%)")
    print("=" * 60)

    # Build model + load Phase 2 weights
    print("\n[1/5] Building model & loading Phase 2 weights...")
    model = build_dp_sam(cfg, num_classes=4)
    ckpt = torch.load(PHASE2_CKPT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt.get('state_dict', ckpt))
    model_state = model.state_dict()
    filtered = {k: v for k, v in state.items()
                if k in model_state and model_state[k].shape == v.shape}
    model.load_state_dict(filtered, strict=False)
    print(f"  Loaded {len(filtered)}/{len(state)} tensors from epoch {ckpt.get('epoch', '?')}")

    # Build datasets
    print("\n[2/5] Loading datasets...")
    train_ds = build_dataset(cfg, 'train')
    val_ds = build_dataset(cfg, 'val')
    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    # 扫描训练 mask，构建过采样权重（含夹杂 -> 3x）
    print("\n[3/5] Scanning masks for oversampling weights...")
    weights = []
    n_incl = 0
    for img_path, mask_path in train_ds.samples:
        m = np.array(Image.open(mask_path))
        has_incl = (m == 1).any()
        weights.append(INCLUSION_WEIGHT if has_incl else 1.0)
        n_incl += int(has_incl)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    print(f"  含夹杂样本: {n_incl}/{len(weights)} -> 权重 {INCLUSION_WEIGHT}x")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, sampler=sampler,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.eval.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    # Train (fit runs ALL epochs internally, returns history list)
    print("\n[4/5] Training...")
    print("-" * 60)
    trainer = Trainer(model, cfg)
    history = trainer.fit(train_loader, val_loader)
    best_miou = trainer.best_miou

    class_names = ['背景', '夹杂', '补丁', '划痕']
    print("\n" + "=" * 60)
    print(f"Training done. Best val mIoU: {best_miou:.2f}%")
    print(f"\n{'Ep':>3} {'mIoU':>7} | per-class IoU")
    best_incl = 0.0
    for h in history:
        iou = h.get('per_class_IoU', [])
        iou_str = '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, iou)) if iou else 'N/A'
        print(f"{h['epoch']:>3} {h.get('mIoU', 0):>7.2f} | {iou_str}")
        if iou:
            best_incl = max(best_incl, iou[1])

    # Final eval: best checkpoint with/without TTA
    print("\n[5/5] Final evaluation on best checkpoint...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_ckpt = torch.load(os.path.join(OUTPUT_DIR, 'best.pth'),
                           map_location='cpu', weights_only=False)
    best_state = best_ckpt.get('model', best_ckpt.get('state_dict', best_ckpt))
    model.load_state_dict({k: v for k, v in best_state.items()
                           if k in model_state and model_state[k].shape == v.shape},
                          strict=False)
    model.to(device)

    m0 = evaluate(model, val_loader, cfg, class_names=class_names, device=device, tta=False)
    m1 = evaluate(model, val_loader, cfg, class_names=class_names, device=device,
                  tta=True, tta_flips=True, tta_rots=False)
    iou0 = m0.get('per_class_IoU', [])
    iou1 = m1.get('per_class_IoU', [])
    print(f"[no-TTA] mIoU={m0['mIoU']:.2f} | " +
          '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, iou0)))
    print(f"[TTA]    mIoU={m1['mIoU']:.2f} | " +
          '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, iou1)))

    incl_final = iou0[1] if iou0 else 0.0
    verdict = 'PASS — 85% 路径成立' if incl_final >= 65.0 else 'FAIL — 需 P3 数据扩容'
    print("\n" + "=" * 60)
    print(f"Phase 4 Complete!")
    print(f"  判据: 夹杂 IoU >= 65% -> 实际 {incl_final:.2f}%  [{verdict}]")
    print(f"  Best val mIoU: {best_miou:.2f}% | TTA: {m1['mIoU']:.2f}%")
    print("=" * 60)

    with open(os.path.join(OUTPUT_DIR, 'result.json'), 'w') as f:
        json.dump({
            'dataset': 'NEU-Seg',
            'phase': 'Phase 4 - P0 inclusion attack',
            'init_from': PHASE2_CKPT,
            'best_mIoU_val': best_miou,
            'best_mIoU_tta': m1['mIoU'],
            'inclusion_IoU': incl_final,
            'inclusion_IoU_tta': iou1[1] if iou1 else 0,
            'criterion_passed': bool(incl_final >= 65.0),
            'history': history,
        }, f, indent=2)


if __name__ == '__main__':
    main()
