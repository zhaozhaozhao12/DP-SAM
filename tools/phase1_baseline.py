"""Phase 1: Baseline reproduction and extension (15 epochs).
Goal: mIoU >= 72% on NEU-Seg.
Config: Exactly matches the proven _quick baseline (68.28% @ 5ep), extended to 15 epochs.
"""
import sys
import os
import json

def main():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from configs.default import build_config
    from dpsam.models.dp_sam import build_dp_sam
    from dpsam.data.datasets import build_dataset
    from dpsam.engine.trainer import Trainer
    from dpsam.engine.evaluator import evaluate
    from dpsam.utils.checkpoint import save_checkpoint

    # Output directory
    OUTPUT_DIR = 'outputs/phase1_baseline'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Build config — EXACTLY matches the proven _quick baseline (68.28% @ 5ep)
    cfg = build_config(**{
        # SAM
        'sam.image_size': 256,
        'sam.checkpoint': 'weights/sam_vit_b_01ec64.pth',

        # Data — same as _quick success (num_workers=0 for Windows safety)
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

        # LoRA — same as _quick success
        'lora.target_modules': ('q', 'v'),
        'lora.r_max': 16,
        'lora.r_min': 4,
        'lora.depth_decay': True,
        'lora.dropout': 0.0,

        # Loss — same as _quick success
        'loss.lam_focal': 1.0,
        'loss.lam_dice': 1.0,
        'loss.lam_boundary': 0.5,
        'loss.lam_dpg': 0.5,
        'loss.boundary_width': 3,
        'loss.boundary_weight_max': 4.0,
        'loss.dice_eps': 1.0,
        'loss.use_boundary': True,

        # Train — extended from 5 to 15 epochs
        'train.epochs': 15,
        'train.batch_size': 8,
        'train.lr': 5e-4,
        'train.weight_decay': 1e-4,
        'train.warmup_epochs': 2,
        'train.min_lr': 1e-6,
        'train.accum_steps': 1,
        'train.use_ema': False,
        'train.val_interval': 1,
        'train.grad_clip': 1.0,
        'train.log_interval': 20,
        'train.early_stop_patience': 20,

        # Eval
        'eval.batch_size': 8,
    })

    # Force basic augmentation (NO advanced augmentation)
    cfg.data.aug_level = 'basic'

    # Save config
    with open(os.path.join(OUTPUT_DIR, 'config.json'), 'w') as f:
        json.dump(cfg.to_dict(), f, indent=2)

    print("=" * 60)
    print("DP-SAM Phase 1: Baseline Reproduction (15 epochs)")
    print("=" * 60)
    print(f"Device: {cfg.train.device}")
    print(f"Epochs: {cfg.train.epochs}")
    print(f"Batch size: {cfg.train.batch_size}")
    print(f"LR: {cfg.train.lr}")
    print(f"Warmup: {cfg.train.warmup_epochs} epochs")
    print(f"AUG_LEVEL: {cfg.data.aug_level} (basic only)")
    print(f"EMA: {cfg.train.use_ema}")
    print(f"LoRA r_max: {cfg.lora.r_max}, target: {cfg.lora.target_modules}")
    print(f"LoRA depth_decay: {cfg.lora.depth_decay}")
    print(f"lam_boundary: {cfg.loss.lam_boundary}")
    print(f"Target: mIoU >= 72% (baseline 68.28% @ 5ep)")
    print("=" * 60)

    # Build model
    print("\n[1/4] Building model...")
    model = build_dp_sam(cfg, num_classes=4)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: total={total:,}, trainable={trainable:,} ({trainable/total*100:.2f}%)")

    # Build datasets
    print("\n[2/4] Loading datasets...")
    train_ds = build_dataset(cfg, 'train')
    val_ds = build_dataset(cfg, 'val')
    print(f"Train: {len(train_ds)} samples")
    print(f"Val: {len(val_ds)} samples")

    # Create data loaders (num_workers=0 for Windows)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # Build trainer
    print("\n[3/4] Building trainer...")
    trainer = Trainer(model, cfg)

    # Train
    print("\n[4/4] Starting training...")
    print("-" * 60)

    best_miou = 0.0
    history = []
    class_names = ['背景', '夹杂', '补丁', '划痕']

    for epoch in range(1, cfg.train.epochs + 1):
        print(f"\nEpoch {epoch}/{cfg.train.epochs}")
        metrics = trainer.fit(train_loader, val_loader)
        print(f"  Train Loss: {metrics['train_loss']:.4f}")
        print(f"  Val mIoU: {metrics['miou']:.4f}")

        # Record history
        record = {
            'epoch': epoch,
            'train_loss': metrics['train_loss'],
            'miou': metrics['miou'],
            'mpa': metrics.get('mpa', 0),
            'dice': metrics.get('dice', 0),
            'biou': metrics.get('biou', 0),
            'hd95': metrics.get('hd95', 0),
            'per_class_iou': metrics.get('per_class_IoU', []),
        }
        history.append(record)

        # Print per-class IoU
        if record['per_class_iou']:
            iou_str = '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, record['per_class_iou']))
            print(f"  Per-class IoU: {iou_str}")

        # Milestone check
        if epoch == 5 and metrics['miou'] < 65:
            print(f"\n  WARNING: Epoch 5 mIoU={metrics['miou']:.2f}% < 65% target.")
        elif epoch == 5:
            print(f"\n  OK: Epoch 5 mIoU={metrics['miou']:.2f}% — Baseline reproduced!")
        elif epoch == 10 and metrics['miou'] < 71:
            print(f"\n  WARNING: Epoch 10 mIoU={metrics['miou']:.2f}% < 71% target.")
        elif epoch == 10:
            print(f"\n  OK: Epoch 10 mIoU={metrics['miou']:.2f}% — On track!")

        # Save best model
        if metrics['miou'] > best_miou:
            best_miou = metrics['miou']
            save_path = os.path.join(OUTPUT_DIR, 'best.pth')
            save_checkpoint(
                save_path,
                model,
                trainer.optimizer,
                trainer.scheduler,
                epoch=epoch,
                metrics={'miou': best_miou, 'loss': metrics['train_loss']},
                cfg_dict=cfg.to_dict(),
            )
            print(f"  * Saved best model (mIoU={best_miou:.2f}%)")

        # Save history every 5 epochs
        if epoch % 5 == 0:
            hist_path = os.path.join(OUTPUT_DIR, 'history.json')
            with open(hist_path, 'w') as f:
                json.dump({
                    'epochs_trained': epoch,
                    'best_mIoU': best_miou,
                    'history': history,
                }, f, indent=2)
            print(f"  * Saved history ({len(history)} epochs)")

    # Final save
    hist_path = os.path.join(OUTPUT_DIR, 'history.json')
    with open(hist_path, 'w') as f:
        json.dump({
            'epochs_trained': cfg.train.epochs,
            'best_mIoU': best_miou,
            'history': history,
        }, f, indent=2)

    result_path = os.path.join(OUTPUT_DIR, 'result.json')
    with open(result_path, 'w') as f:
        json.dump({
            'dataset': 'NEU-Seg',
            'phase': 'Phase 1 - Baseline',
            'image_size': cfg.sam.image_size,
            'epochs': cfg.train.epochs,
            'batch_size': cfg.train.batch_size,
            'lr': cfg.train.lr,
            'best_mIoU': best_miou,
            'target_mIoU': 72.0,
            'target_achieved': best_miou >= 72.0,
            'history': history,
        }, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Phase 1 Complete! Best mIoU: {best_miou:.2f}%")
    print(f"Target: 72% — {'ACHIEVED' if best_miou >= 72 else 'NOT YET'}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
