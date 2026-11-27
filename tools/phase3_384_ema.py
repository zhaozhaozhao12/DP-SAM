"""Phase 3: Higher resolution (384) + EMA fine-tune from Phase 2 best (78.46% mIoU).
Goal: mIoU >= 82% (val), then TTA eval for final boost.

Changes vs Phase 2:
  - image_size 256 -> 384 (small defects like inclusions get 2.25x pixels)
  - batch_size 8 -> 4, accum_steps 1 -> 2 (effective batch still 8, VRAM safe)
  - EMA enabled: decay=0.999, start_epoch=4 (model already converged, safe)
  - lr 3e-4 -> 2e-4, epochs 10
  - train.save_dir set explicitly so trainer saves best.pth/history.json in place
  - Fixed: call trainer.fit() ONCE (it runs all epochs internally, returns list)
  - Final: TTA evaluation (hflip+vflip) on best checkpoint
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
    from dpsam.engine.evaluator import evaluate

    OUTPUT_DIR = 'outputs/phase3_384_ema'
    PHASE2_CKPT = 'outputs/phase2_tversky/best.pth'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cfg = build_config(**{
        # SAM — higher resolution
        'sam.image_size': 384,
        'sam.checkpoint': 'weights/sam_vit_b_01ec64.pth',

        # Data — same augmentation as Phase 1/2 (proven)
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

        # LoRA — unchanged
        'lora.target_modules': ('q', 'v'),
        'lora.r_max': 16,
        'lora.r_min': 4,
        'lora.depth_decay': True,
        'lora.dropout': 0.0,

        # Loss — keep Phase 2 recipe (Tversky + label smoothing)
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

        # Train — fine-tune with EMA
        'train.epochs': 10,
        'train.batch_size': 4,
        'train.accum_steps': 2,
        'train.lr': 2e-4,
        'train.weight_decay': 1e-4,
        'train.warmup_epochs': 1,
        'train.min_lr': 1e-6,
        'train.use_ema': True,
        'train.ema_decay': 0.999,
        'train.ema_start_epoch': 4,
        'train.val_interval': 1,
        'train.grad_clip': 1.0,
        'train.log_interval': 40,
        'train.early_stop_patience': 20,
        'train.save_dir': OUTPUT_DIR,

        # Eval
        'eval.batch_size': 4,
    })

    cfg.data.aug_level = 'basic'

    with open(os.path.join(OUTPUT_DIR, 'config.json'), 'w') as f:
        json.dump(cfg.to_dict(), f, indent=2)

    print("=" * 60)
    print("DP-SAM Phase 3: 384px + EMA Fine-tune (10 epochs)")
    print("=" * 60)
    print(f"Init from: {PHASE2_CKPT} (mIoU 78.46%)")
    print(f"Image size: 384 (Phase 1/2 was 256)")
    print(f"Batch: 4 x accum 2 = 8 effective")
    print(f"LR: {cfg.train.lr}, warmup {cfg.train.warmup_epochs} ep")
    print(f"EMA: decay={cfg.train.ema_decay}, start_epoch={cfg.train.ema_start_epoch}")
    print(f"Target: mIoU >= 82%")
    print("=" * 60)

    # Build model
    print("\n[1/4] Building model...")
    model = build_dp_sam(cfg, num_classes=4)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: total={total:,}, trainable={trainable:,} ({trainable/total*100:.2f}%)")

    # Load Phase 2 weights (rel_pos/pos_embed will mismatch due to size change — expected)
    # NOTE: strict=False only tolerates missing/unexpected keys, NOT shape mismatch.
    # So filter out mismatched keys manually before loading.
    print("\n[2/4] Loading Phase 2 best weights...")
    ckpt = torch.load(PHASE2_CKPT, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt.get('state_dict', ckpt))
    model_state = model.state_dict()
    skipped = [k for k, v in state.items()
               if k in model_state and model_state[k].shape != v.shape]
    filtered = {k: v for k, v in state.items()
                if k in model_state and model_state[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"  Loaded from epoch {ckpt.get('epoch', '?')}")
    print(f"  Loaded {len(filtered)}/{len(state)} tensors; skipped {len(skipped)} (size mismatch, keep default init)")
    if skipped:
        print(f"    e.g. {skipped[:3]}")

    # Build datasets
    print("\n[3/4] Loading datasets...")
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

    # Build trainer and train (fit runs ALL epochs internally, returns history list)
    print("\n[4/4] Starting training...")
    print("-" * 60)
    trainer = Trainer(model, cfg)
    history = trainer.fit(train_loader, val_loader)

    # Process results
    best_miou = trainer.best_miou
    print("\n" + "=" * 60)
    print(f"Phase 3 training done. Best val mIoU: {best_miou:.2f}%")

    class_names = ['背景', '夹杂', '补丁', '划痕']
    print(f"\n{'Ep':>3} {'mIoU':>7} {'Dice':>7} | per-class IoU")
    for h in history:
        iou = h.get('per_class_IoU', [])
        iou_str = '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, iou)) if iou else 'N/A'
        print(f"{h['epoch']:>3} {h.get('mIoU', 0):>7.2f} {h.get('Dice', 0):>7.2f} | {iou_str}")

    # ---- Final TTA evaluation on best checkpoint ----
    print("\n[TTA] Loading best checkpoint for TTA evaluation...")
    best_ckpt = torch.load(os.path.join(OUTPUT_DIR, 'best.pth'),
                           map_location=cfg.train.device if cfg.train.device != 'auto' else 'cuda',
                           weights_only=False)
    best_state = best_ckpt.get('model', best_ckpt.get('state_dict', best_ckpt))
    model.load_state_dict(best_state, strict=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    tta_metrics = evaluate(model, val_loader, cfg, class_names=class_names,
                           device=device, tta=True, tta_flips=True, tta_rots=False)
    print(f"\n[TTA] mIoU: {tta_metrics['mIoU']:.2f}% (best non-TTA: {best_miou:.2f}%)")
    tta_iou = tta_metrics.get('per_class_IoU', [])
    if tta_iou:
        print(f"[TTA] Per-class: " + '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, tta_iou)))

    # Save final result
    with open(os.path.join(OUTPUT_DIR, 'result.json'), 'w') as f:
        json.dump({
            'dataset': 'NEU-Seg',
            'phase': 'Phase 3 - 384px + EMA',
            'init_from': PHASE2_CKPT,
            'image_size': cfg.sam.image_size,
            'epochs': cfg.train.epochs,
            'best_mIoU_val': best_miou,
            'best_mIoU_tta': tta_metrics['mIoU'],
            'per_class_IoU_tta': tta_iou,
            'target_mIoU': 82.0,
            'target_achieved': best_miou >= 82.0,
            'history': history,
        }, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Phase 3 Complete!")
    print(f"  Val mIoU (no TTA): {best_miou:.2f}%")
    print(f"  Val mIoU (TTA):    {tta_metrics['mIoU']:.2f}%")
    print(f"  Target 82% — {'ACHIEVED' if best_miou >= 82 else 'NOT YET'}")
    print(f"  Results: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
