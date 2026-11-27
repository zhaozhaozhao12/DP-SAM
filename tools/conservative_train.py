"""Conservative DP-SAM training - step-by-step optimization."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from configs.default import build_config
from dpsam.models.dp_sam import build_dp_sam
from dpsam.data.datasets import build_dataset
from dpsam.engine.trainer import Trainer
from dpsam.utils.checkpoint import save_checkpoint, load_checkpoint

# Build base config (similar to the successful debug run)
cfg = build_config(**{
    'sam.image_size': 256,
    'sam.checkpoint': 'weights/sam_vit_b_01ec64.pth',
    'data.dataset': 'NEU-Seg',
    'data.root': 'data/NEU-Seg',
    'data.num_classes': 4,
    'loss.lam_boundary': 2.0,
    'loss.label_smoothing': 0.05,
    'train.epochs': 50,
    'train.batch_size': 4,
    'train.lr': 5e-4,  # Conservative LR
    'train.weight_decay': 1e-4,
    'train.warmup_epochs': 3,  # Short warmup
    'train.accum_steps': 1,  # No accumulation initially
    'train.use_ema': False,  # Disable EMA initially
    'lora.r_max': 8,  # Back to original r=8
    'lora.target_modules': ('q', 'v'),  # Back to original targets
})

print("=" * 60)
print("DP-SAM Conservative Training (Baseline)")
print("=" * 60)
print(f"Device: {cfg.train.device}")
print(f"Epochs: {cfg.train.epochs}")
print(f"Batch size: {cfg.train.batch_size}")
print(f"LR: {cfg.train.lr}")
print(f"Warmup: {cfg.train.warmup_epochs} epochs")
print(f"AUG_LEVEL: basic (no advanced augmentation)")
print(f"EMA: False")
print(f"LoRA r_max: {cfg.lora.r_max}")
print(f"LoRA target: {cfg.lora.target_modules}")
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

# Create data loaders (basic augmentation only)
train_loader = DataLoader(
    train_ds,
    batch_size=cfg.train.batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
)
val_loader = DataLoader(
    val_ds,
    batch_size=cfg.train.batch_size * 2,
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
save_dir = 'outputs/conservative_baseline'
os.makedirs(save_dir, exist_ok=True)

for epoch in range(1, cfg.train.epochs + 1):
    print(f"\nEpoch {epoch}/{cfg.train.epochs}")
    metrics = trainer.fit(train_loader, val_loader)
    print(f"  Train Loss: {metrics['train_loss']:.4f}")
    print(f"  Val mIoU: {metrics['miou']:.4f}")

    # Save best model
    if metrics['miou'] > best_miou:
        best_miou = metrics['miou']
        save_path = os.path.join(save_dir, 'best.pth')
        save_checkpoint(
            save_path,
            model,
            trainer.optimizer,
            trainer.scheduler,
            epoch=epoch,
            metrics={'miou': best_miou, 'loss': metrics['train_loss']},
            cfg_dict=cfg.to_dict(),
            ema_state=None,
        )
        print(f"  * Saved best model (mIoU={best_miou:.4f})")

    # Early stopping if we reach target
    if best_miou >= 0.85:
        print(f"\n✓ Target mIoU=85% reached at epoch {epoch}!")
        break

print("\n" + "=" * 60)
print(f"Training completed! Best mIoU: {best_miou:.4f}")
print("=" * 60)
