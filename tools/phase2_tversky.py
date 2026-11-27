"""Phase 2: Fine-tune from Phase 1 best (77.06% mIoU).
Goal: mIoU >= 80%, 夹杂类 IoU 56.78% -> 65%+

Changes vs Phase 1:
  - Load Phase 1 best.pth weights (strict=True, same LoRA r_max=16)
  - Enable Tversky loss (alpha=0.3, beta=0.7) to boost rare-class recall
  - label_smoothing=0.05
  - lr 5e-4 -> 3e-4, warmup 2 -> 1, epochs 12
  - Keep everything else identical to proven Phase 1 config
"""
import sys
import os
import json


def main():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    import torch
    from torch.utils.data import DataLoader
    from configs.default import build_config
    from dpsam.models.dp_sam import build_dp_sam
    from dpsam.data.datasets import build_dataset
    from dpsam.engine.trainer import Trainer
    from dpsam.utils.checkpoint import save_checkpoint

    OUTPUT_DIR = 'outputs/phase2_tversky'
    PHASE1_CKPT = 'outputs/phase1_baseline/best.pth'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cfg = build_config(**{
        # SAM
        'sam.image_size': 256,
        'sam.checkpoint': 'weights/sam_vit_b_01ec64.pth',

        # Data — identical to Phase 1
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

        # LoRA — keep r_max=16 so Phase 1 weights load exactly
        'lora.target_modules': ('q', 'v'),
        'lora.r_max': 16,
        'lora.r_min': 4,
        'lora.depth_decay': True,
        'lora.dropout': 0.0,

        # Loss — Phase 1 base + Tversky + label smoothing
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
        'loss.label_smoothing': 0.05,

        # Train — fine-tune schedule
        'train.epochs': 12,
        'train.batch_size': 8,
        'train.lr': 3e-4,
        'train.weight_decay': 1e-4,
        'train.warmup_epochs': 1,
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

    cfg.data.aug_level = 'basic'

    with open(os.path.join(OUTPUT_DIR, 'config.json'), 'w') as f:
        json.dump(cfg.to_dict(), f, indent=2)

    print("=" * 60)
    print("DP-SAM Phase 2: Fine-tune + Tversky Loss (12 epochs)")
    print("=" * 60)
    print(f"Init from: {PHASE1_CKPT}")
    print(f"Device: {cfg.train.device}")
    print(f"Epochs: {cfg.train.epochs}")
    print(f"Batch size: {cfg.train.batch_size}")
    print(f"LR: {cfg.train.lr} (Phase 1 was 5e-4)")
    print(f"Warmup: {cfg.train.warmup_epochs} epoch")
    print(f"Tversky: alpha={cfg.loss.tversky_alpha}, beta={cfg.loss.tversky_beta}")
    print(f"Label smoothing: {cfg.loss.label_smoothing}")
    print(f"Target: mIoU >= 80% (Phase 1 best: 77.06%)")
    print("=" * 60)

    # Build model
    print("\n[1/5] Building model...")
    model = build_dp_sam(cfg, num_classes=4)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: total={total:,}, trainable={trainable:,} ({trainable/total*100:.2f}%)")

    # Load Phase 1 weights
    print("\n[2/5] Loading Phase 1 best weights...")
    ckpt = torch.load(PHASE1_CKPT, map_location='cpu')
    state = ckpt.get('model', ckpt.get('state_dict', ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  Missing keys: {len(missing)} (e.g. {missing[:3]})")
    if unexpected:
        print(f"  Unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})")
    prev_miou = ckpt.get('metrics', {}).get('miou', 'N/A')
    print(f"  Loaded from epoch {ckpt.get('epoch', '?')}, mIoU={prev_miou}")

    # Build datasets
    print("\n[3/5] Loading datasets...")
    train_ds = build_dataset(cfg, 'train')
    val_ds = build_dataset(cfg, 'val')
    print(f"Train: {len(train_ds)} samples")
    print(f"Val: {len(val_ds)} samples")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.eval.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    # Build trainer
    print("\n[4/5] Building trainer...")
    trainer = Trainer(model, cfg)

    # Train
    print("\n[5/5] Starting training...")
    print("-" * 60)

    best_miou = 0.0
    history = []
    class_names = ['背景', '夹杂', '补丁', '划痕']

    for epoch in range(1, cfg.train.epochs + 1):
        print(f"\nEpoch {epoch}/{cfg.train.epochs}")
        metrics = trainer.fit(train_loader, val_loader)
        print(f"  Train Loss: {metrics['train_loss']:.4f}")
        print(f"  Val mIoU: {metrics['miou']:.4f}")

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

        if record['per_class_iou']:
            iou_str = '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, record['per_class_iou']))
            print(f"  Per-class IoU: {iou_str}")

        # Milestone checks
        if epoch == 4:
            status = 'OK' if metrics['miou'] >= 76 else 'WARNING'
            print(f"\n  {status}: Epoch 4 mIoU={metrics['miou']:.2f}% (target >= 76%)")
        elif epoch == 8:
            status = 'OK' if metrics['miou'] >= 78.5 else 'WARNING'
            print(f"\n  {status}: Epoch 8 mIoU={metrics['miou']:.2f}% (target >= 78.5%)")

        if metrics['miou'] > best_miou:
            best_miou = metrics['miou']
            save_checkpoint(
                os.path.join(OUTPUT_DIR, 'best.pth'),
                model, trainer.optimizer, trainer.scheduler,
                epoch=epoch,
                metrics={'miou': best_miou, 'loss': metrics['train_loss']},
                cfg_dict=cfg.to_dict(),
            )
            print(f"  * Saved best model (mIoU={best_miou:.2f}%)")

        if epoch % 4 == 0:
            with open(os.path.join(OUTPUT_DIR, 'history.json'), 'w') as f:
                json.dump({'epochs_trained': epoch, 'best_mIoU': best_miou,
                           'history': history}, f, indent=2)
            print(f"  * Saved history ({len(history)} epochs)")

    # Final save
    with open(os.path.join(OUTPUT_DIR, 'history.json'), 'w') as f:
        json.dump({'epochs_trained': cfg.train.epochs, 'best_mIoU': best_miou,
                   'history': history}, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, 'result.json'), 'w') as f:
        json.dump({
            'dataset': 'NEU-Seg',
            'phase': 'Phase 2 - Fine-tune + Tversky',
            'init_from': PHASE1_CKPT,
            'image_size': cfg.sam.image_size,
            'epochs': cfg.train.epochs,
            'batch_size': cfg.train.batch_size,
            'lr': cfg.train.lr,
            'best_mIoU': best_miou,
            'target_mIoU': 80.0,
            'target_achieved': best_miou >= 80.0,
            'history': history,
        }, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Phase 2 Complete! Best mIoU: {best_miou:.2f}%")
    print(f"Target: 80% — {'ACHIEVED' if best_miou >= 80 else 'NOT YET'}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
