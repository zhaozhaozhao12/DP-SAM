# -*- coding: utf-8 -*-
"""诊断：只训练 HFB 时，梯度能否真的流回这十几个参数。

用于在长时间训练之前/之中快速排除「模块没接上」这类静默失败——
若 gamma.grad 为 0，跑满 8 个 epoch 也只是浪费时间。
CPU 即可运行。
"""

import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import torch                                             # noqa: E402
import torch.nn.functional as F                          # noqa: E402

from _common import (_cast, make_config, make_loaders,   # noqa: E402
                     make_model)
from train_hfb import _load_run_overrides                # noqa: E402

CKPT = "outputs/paper/E2_baseline/dpsam/best.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gamma-init", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    a = argparse.Namespace(
        dataset="NEU-Seg", data_root=None,
        sam_ckpt="weights/sam_vit_b_01ec64.pth",
        image_size=256, num_classes=None, lite=False, seed=42,
        output="outputs/_diag_hfb", device=args.device, variant="",
        ckpt=CKPT, num_workers=0)

    ov = _load_run_overrides(CKPT)
    ov.pop("train.save_dir", None)
    ov.update({
        "hfb.enabled": True, "hfb.gamma_init": args.gamma_init,
        "train.train_hfb": True, "train.train_input_adapter": False,
        "train.train_lora": False, "train.train_dpg": False,
        "train.train_prompt_encoder": False, "train.train_decoder": False,
        "train.train_encoder": False, "train.use_ema": False,
    })
    cfg = make_config(a, ov)
    cfg.train.batch_size = args.batch

    model, device = make_model(cfg, ckpt=CKPT)
    model.train()

    tr = [p for p in model.parameters() if p.requires_grad]
    print(f"\n可训练张量 {len(tr)} 个：")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(f"   {n}  {tuple(p.shape)}")

    tl, _ = make_loaders(cfg, num_workers=0)
    batch = next(iter(tl))
    img, mask = batch["image"].to(device), batch["mask"].to(device)
    print(f"\n输入 {tuple(img.shape)}  标签 {tuple(mask.shape)}")
    print(f"输入值域 [{img.min():.3f}, {img.max():.3f}]")

    out = model(img)
    logits = out["logits"]
    if logits.shape[-2:] != mask.shape[-2:]:
        logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear",
                               align_corners=False)
    loss = F.cross_entropy(logits, mask.long())
    loss.backward()

    print(f"\nCE loss = {loss.item():.4f}")
    print("HFB 参数梯度：")
    bad = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = p.grad
        if g is None:
            print(f"   {n}: grad 为 None  ✗")
            bad.append(n)
        else:
            gmax = g.abs().max().item()
            print(f"   {n}: |grad|max = {gmax:.6e}  {'✓' if gmax > 0 else '✗ 为零'}")
            if gmax == 0:
                bad.append(n)

    # 顺带报告 clamp 截断比例：被截断的像素梯度为零，比例过高会削弱学习信号
    with torch.no_grad():
        g = img
        if g.size(1) == 3:
            g = (0.299 * g[:, 0:1] + 0.587 * g[:, 1:2] + 0.114 * g[:, 2:3])
        lo, hi = g.amin(dim=(1, 2, 3), keepdim=True), g.amax(dim=(1, 2, 3),
                                                              keepdim=True)
        gn = ((g - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        hfb = model.input_adapter.hfb
        enh, gate = hfb.debug_gain(gn)
        outv = gn + gate * enh
        clipped = ((outv > 1.0) | (outv < 0.0)).float().mean().item()
        print(f"\nenhancement 幅值：mean |h| = {enh.abs().mean():.4f}")
        print(f"被 clamp 截断的像素比例 = {clipped:.2%}")

    print("\n结论：" + ("梯度通路正常" if not bad else f"存在无梯度参数 {bad}"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
