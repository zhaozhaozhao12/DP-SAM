"""Quick training script for DP-SAM optimization test."""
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
from dpsam.engine.evaluator import evaluate
from dpsam.utils.checkpoint import save_checkpoint

# Build config with optimized hyperparameters
cfg = build_config(**{
    'sam.image_size': 256,
    'sam.checkpoint': 'weights/sam_vit_b_01ec64.pth',
    'data.dataset': 'NEU-Seg',
    'data.root': 'data/NEU-Seg',
    'data.num_classes': 4,
    'loss.lam_boundary': 2.0,
    'loss.label_smoothing': 0.05,
    'train.epochs': 3,
    'train.batch_size': 4,
    'train.lr': 1e-3,
    'train.weight_decay': 5e-4,
    'train.warmup_epochs': 5,
    'train.accum_steps': 2,
    'train.use_ema': True,
    'lora.r_max': 32,
    'lora.target_modules': ('q', 'v', 'k', 'o'),
})

# Apply advanced augmentation
cfg.data.aug_level = 'advanced'
cfg.data.color_jitter = 0.3
cfg.data.blur_sigma = 1.5
cfg.data.cutout_n_holes = 3
cfg.data.defect_insert_prob = 0.3

print("=" * 60)
print("DP-SAM Optimized Training Test")
print("=" * 60)
print(f"Device: {cfg.train.device}")
print(f"Epochs: {cfg.train.epochs}")
print(f"Batch size: {cfg.train.batch_size}")
print(f"LR: {cfg.train.lr}")
print(f"Warmup: {cfg.train.warmup_epochs} epochs")
print(f"AUG_LEVEL: {cfg.data.aug_level}")
print(f"EMA: {cfg.train.use_ema}")
print(f"LoRA r_max: {cfg.lora.r_max}")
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

# Create data loaders
train_loader = DataLoader(
    train_ds,
    batch_size=cfg.train.batch_size,
    shuffle=True,
    num_workers=0,  # Windows compatibility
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
for epoch in range(1, cfg.train.epochs + 1):
    print(f"\nEpoch {epoch}/{cfg.train.epochs}")
    metrics = trainer.fit(train_loader, val_loader)
    print(f"  Train Loss: {metrics['train_loss']:.4f}")
    print(f"  Val mIoU: {metrics['miou']:.4f}")

    # Save best model
    if metrics['miou'] > best_miou:
        best_miou = metrics['miou']
        save_dir = 'outputs/test_optimized_3ep'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'best.pth')
        save_checkpoint(
            save_path,
            model,
            trainer.optimizer,
            trainer.scheduler,
            epoch=epoch,
            metrics={'miou': best_miou, 'loss': metrics['train_loss']},
            cfg_dict=cfg.to_dict(),
            ema_state=trainer.ema.state_dict() if trainer.ema else None,
        )
        print(f"  * Saved best model (mIoU={best_miou:.4f})")

print("\n" + "=" * 60)
print(f"Training completed! Best mIoU: {best_miou:.4f}")
print("=" * 60)
