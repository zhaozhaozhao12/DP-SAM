"""Evaluate raw (non-EMA) Phase 3 model at 384, and Phase 2 model at 256 with TTA.

Background: Phase 3 training logs only showed EMA-shadow metrics (stuck at 74.70%
due to EMA applying the initial snapshot for epochs 1-4 and decaying very slowly).
The saved best.pth contains the RAW trained weights (restore() runs before save),
whose true performance was never measured. This script measures it.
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
    from dpsam.engine.evaluator import evaluate

    class_names = ['背景', '夹杂', '补丁', '划痕']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = {}

    def eval_model(name, ckpt_path, image_size, base_overrides):
        print("\n" + "=" * 60)
        print(f"Evaluating: {name} @ {image_size}px")
        print("=" * 60)
        overrides = dict(base_overrides)
        overrides['sam.image_size'] = image_size
        cfg = build_config(**overrides)
        cfg.data.aug_level = 'basic'

        model = build_dp_sam(cfg, num_classes=4)
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state = ckpt.get('model', ckpt.get('state_dict', ckpt))
        model_state = model.state_dict()
        filtered = {k: v for k, v in state.items()
                    if k in model_state and model_state[k].shape == v.shape}
        model.load_state_dict(filtered, strict=False)
        model.to(device)
        print(f"Loaded {len(filtered)}/{len(state)} tensors from epoch {ckpt.get('epoch', '?')}")

        val_ds = build_dataset(cfg, 'val')
        val_loader = DataLoader(val_ds, batch_size=cfg.eval.batch_size,
                                shuffle=False, num_workers=0, pin_memory=True)

        # No TTA
        m0 = evaluate(model, val_loader, cfg, class_names=class_names, device=device, tta=False)
        iou0 = m0.get('per_class_IoU', [])
        print(f"[no-TTA] mIoU={m0['mIoU']:.2f} Dice={m0.get('Dice', 0):.2f} mPA={m0.get('mPA', 0):.2f}")
        if iou0:
            print(f"         per-class: " + '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, iou0)))

        # With TTA
        m1 = evaluate(model, val_loader, cfg, class_names=class_names, device=device,
                      tta=True, tta_flips=True, tta_rots=False)
        iou1 = m1.get('per_class_IoU', [])
        print(f"[TTA]    mIoU={m1['mIoU']:.2f} Dice={m1.get('Dice', 0):.2f} mPA={m1.get('mPA', 0):.2f}")
        if iou1:
            print(f"         per-class: " + '  '.join(f"{n}:{v:.2f}" for n, v in zip(class_names, iou1)))

        results[name] = {
            'image_size': image_size,
            'no_tta': {'mIoU': m0['mIoU'], 'Dice': m0.get('Dice', 0), 'per_class': iou0},
            'tta': {'mIoU': m1['mIoU'], 'Dice': m1.get('Dice', 0), 'per_class': iou1},
        }
        del model
        torch.cuda.empty_cache()

    base = {
        'sam.checkpoint': 'weights/sam_vit_b_01ec64.pth',
        'data.dataset': 'NEU-Seg',
        'data.root': 'data/NEU-Seg',
        'data.num_classes': 4,
        'data.num_workers': 0,
        'lora.target_modules': ('q', 'v'),
        'lora.r_max': 16,
        'lora.r_min': 4,
        'lora.depth_decay': True,
        'eval.batch_size': 4,
    }

    # 1. Phase 3 raw trained model @ 384 (never evaluated without EMA shadow)
    eval_model('phase3_raw_384', 'outputs/phase3_384_ema/best.pth', 384, base)

    # 2. Phase 2 best @ 256 (reference + TTA quick win)
    eval_model('phase2_256', 'outputs/phase2_tversky/best.pth', 256, base)

    # Save comparison
    out = 'outputs/phase3_384_ema/eval_comparison.json'
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, r in results.items():
        print(f"{name}: no-TTA {r['no_tta']['mIoU']:.2f}% | TTA {r['tta']['mIoU']:.2f}%")
    print(f"Saved: {out}")


if __name__ == '__main__':
    main()
