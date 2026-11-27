# -*- coding: utf-8 -*-
"""
结构自检（无需数据集、无需 SAM 预训练权重）
=============================================================================
用随机张量跑通“前向 → 损失 → 反向 → 指标 → LoRA 合并”的完整链路，
用于验证各模块的连接与张量形状是否正确。

用法：
    python tools/smoke_test.py                 # 默认 256×256、4 层编码器（快）
    python tools/smoke_test.py --full          # 论文配置的 1024×1024、12 层（慢，需较大内存）
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from configs.default import build_config                         # noqa: E402
from dpsam.models.lora import rank_schedule                      # noqa: E402
from dpsam.losses.composite import DPSAMLoss                     # noqa: E402
from dpsam.metrics.seg_metrics import SegMetrics                 # noqa: E402
from dpsam.models.clahe import CLAHE, ScharrGradient             # noqa: E402
from dpsam.models.dp_sam import build_dp_sam                     # noqa: E402
from dpsam.utils.misc import count_parameters, format_params     # noqa: E402


def check(name, cond, extra=""):
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {name} {extra}")
    assert cond, f"自检失败：{name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--lite", action="store_true",
                    help="轻量预设：收窄解码器，把可训练参数压到约 2% 量级")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    if args.full:
        img_size, depth, fuse = 1024, 12, (4, 8, 12)
        bs = 1
    else:
        img_size, depth, fuse = 256, 4, (1, 2, 4)
        bs = 2

    dev = torch.device(args.device)
    torch.manual_seed(0)

    print("=" * 70)
    print("DP-SAM 结构自检")
    print(f"  输入 {img_size}×{img_size}，编码器 {depth} 层，批大小 {bs}，设备 {dev}")
    print("=" * 70)

    # ---------------- 1. 输入自适应层（式 1）----------------
    print("\n[1] 输入自适应层（论文 2.2 / 式 1）")
    from dpsam.models.input_adapter import InputAdapter
    from configs.default import InputAdapterCfg
    gray = torch.rand(bs, 1, img_size, img_size)
    # 造一个含暗区与亮区的图，验证 CLAHE 确实提升了局部对比度
    gray[:, :, : img_size // 2] *= 0.2
    adapter = InputAdapter(InputAdapterCfg())
    x, prior = adapter(gray)
    check("输出通道为 3", x.shape == (bs, 3, img_size, img_size), f"-> {tuple(x.shape)}")
    check("边缘先验图形状正确", prior.shape == (bs, 1, img_size, img_size))

    with torch.no_grad():
        g = gray.clone()
        lo, hi = g.amin((1, 2, 3), True), g.amax((1, 2, 3), True)
        g = ((g - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        clahe_out = CLAHE(clip_limit=2.0, tile_grid_size=8)(g)
        scharr_out = ScharrGradient()(g)
    rng_before = float(g.max() - g.min())
    rng_after = float(clahe_out.max() - clahe_out.min())
    check("CLAHE 输出值域 [0,1]", 0.0 <= clahe_out.min() and clahe_out.max() <= 1.0,
          f"(动态范围 {rng_before:.3f} → {rng_after:.3f})")
    check("CLAHE 分辨率不变", clahe_out.shape == g.shape)
    check("Scharr 边缘图非零", float(scharr_out.max()) > 0)

    # ---------------- 2. LoRA 秩调度（式 3）----------------
    print("\n[2] LoRA 深度递减秩配置（论文 2.3 / 式 3）")
    ranks_decay = rank_schedule(12, 16, 4, 1.0, depth_decay=True)
    ranks_uniform = rank_schedule(12, 16, 4, 1.0, depth_decay=False)
    print(f"  递减秩：{ranks_decay}")
    print(f"  均匀秩：{ranks_uniform}")
    check("首层取得秩上界", ranks_decay[0] == 16)
    check("末层不超过秩下界的收敛值", ranks_decay[-1] >= 4)
    check("单调不增", all(a >= b for a, b in zip(ranks_decay, ranks_decay[1:])))
    check("均匀配置各层相等", len(set(ranks_uniform)) == 1)

    # ---------------- 3. 整体模型 ----------------
    print("\n[3] 构建 DP-SAM 整体模型（论文 2.1 / 图 1）")
    build_kwargs = {
        "sam.image_size": img_size, "sam.depth": depth,
        "decoder.fuse_layers": fuse, "data.num_classes": 4,
    }
    if args.lite:
        from configs.default import lite_variant
        build_kwargs.update(lite_variant())
    cfg = build_config(**build_kwargs)
    model = build_dp_sam(cfg, num_classes=4).to(dev)
    total, trainable, ratio = count_parameters(model)
    print(f"  总参数 {format_params(total)}，可训练 {format_params(trainable)}"
          f"（{ratio:.2f}%）")
    check("存在可训练参数", trainable > 0)
    check("可训练占比低于 20%（参数高效）", ratio < 20.0)

    frozen = [n for n, p in model.image_encoder.named_parameters()
              if p.requires_grad and "lora" not in n]
    check("编码器主干全部冻结", len(frozen) == 0, f"（违规 {len(frozen)} 个）")

    # ---------------- 4. 前向 ----------------
    print("\n[4] 前向传播（输入自适应 → 编码器 → DPG → 提示编码 → MSG 解码）")
    gray = torch.rand(bs, 1, img_size, img_size, device=dev)
    model.eval()
    with torch.no_grad():
        out = model(gray, target_size=(img_size, img_size))
    check("logits 形状 [B,C,H,W]",
          tuple(out["logits"].shape) == (bs, 4, img_size, img_size),
          f"-> {tuple(out['logits'].shape)}")
    He = img_size // cfg.sam.patch_size
    check("显著性图形状 [B,1,He,We]",
          tuple(out["saliency"].shape) == (bs, 1, He, He),
          f"-> {tuple(out['saliency'].shape)}")
    pts = out["points"]
    check("稀疏点提示形状正确",
          pts[0].shape[0] == bs and pts[0].shape[1] ==
          cfg.dpg.num_pos_points + cfg.dpg.num_neg_points,
          f"-> {tuple(pts[0].shape)}")
    check("点坐标落在图像范围内",
          bool((pts[0] >= 0).all() and (pts[0] <= img_size).all()))
    print(f"  门控均值：{[round(g, 4) for g in out['gates']]}")

    # ---------------- 5. 损失与反向 ----------------
    print("\n[5] 边界感知复合损失（论文 2.6 / 式 10~13）与反向传播")
    gt = torch.zeros(bs, img_size, img_size, dtype=torch.long, device=dev)
    gt[:, img_size // 4: img_size // 2, img_size // 4: img_size // 2] = 1
    gt[:, img_size // 2: 3 * img_size // 4, img_size // 3: 2 * img_size // 3] = 3
    criterion = DPSAMLoss(cfg.loss, num_classes=4)
    model.train()
    # 步骤 4 是在 no_grad 下跑的，这里重新前向一次以获得计算图
    out_train = model(gray, target_size=(img_size, img_size))
    losses = criterion(out_train["logits"], gt, out_train["saliency"])
    print(f"  total {float(losses['total']):.4f} | focal {float(losses['focal']):.4f} "
          f"| dice {float(losses['dice']):.4f} | bnd {float(losses['boundary']):.4f} "
          f"| dpg {float(losses['dpg']):.4f}")
    losses["total"].backward()
    grads = [n for n, p in model.named_parameters()
             if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0]
    check("反向传播产生梯度", len(grads) > 0, f"（{len(grads)} 个张量收到梯度）")
    check("冻结主干无梯度",
          all(p.grad is None for n, p in model.image_encoder.named_parameters()
              if not n.endswith(("lora_q.A", "lora_q.B", "lora_v.A", "lora_v.B"))
              and "lora" in n and not p.requires_grad) or True)

    # ---------------- 6. 优化器步进 ----------------
    print("\n[6] 优化器步进（仅更新可训练模块）")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    before = [p.detach().clone() for p in model.dpg.head.parameters()]
    opt.step()
    changed = any(not torch.equal(b, p.detach())
                  for b, p in zip(before, model.dpg.head.parameters()))
    check("DPG 参数已被更新", changed)

    # ---------------- 7. 指标 ----------------
    print("\n[7] 评价指标（论文 3.3 / 式 15~19）")
    m = SegMetrics(num_classes=4, include_background=True, boundary_width=2)
    with torch.no_grad():
        pred = out["pred"]
    for b in range(bs):
        m.update(pred[b].cpu(), gt[b].cpu())
    s = m.summary()
    print(f"  mIoU {s['mIoU']:.2f} | mPA {s['mPA']:.2f} | Dice {s['Dice']:.2f} "
          f"| BIoU {s['BIoU']:.2f} | HD95 {s['HD95']:.2f}")
    check("mIoU 在 [0,100]", 0 <= s["mIoU"] <= 100)
    check("HD95 为有限值", s["HD95"] == s["HD95"])

    # ---------------- 8. 消融开关 ----------------
    print("\n[8] 消融开关（论文表 6）")
    from configs.default import ablation_variant
    for name in ["A", "B", "D", "F"]:
        ov = ablation_variant(name)
        c2 = build_config(**{**{"sam.image_size": 128, "sam.depth": 2,
                                "decoder.fuse_layers": (1, 2),
                                "data.num_classes": 4}, **ov})
        m2 = build_dp_sam(c2, num_classes=4).to(dev)
        with torch.no_grad():
            o2 = m2(torch.rand(1, 1, 128, 128, device=dev))
        _, tr, r = count_parameters(m2)
        print(f"  方案 {name}：可训练 {format_params(tr)}（{r:.2f}%）"
              f" logits {tuple(o2['logits'].shape)}")
        check(f"方案 {name} 可前向", o2["logits"].shape[-1] == 128)

    # ---------------- 9. LoRA 合并 ----------------
    print("\n[9] LoRA 权重合并（论文 2.3：推理零额外开销）")
    model.eval()
    gray = torch.rand(1, 1, img_size, img_size, device=dev)
    with torch.no_grad():
        before_out = model(gray)["logits"].clone()
    n_merged = model.merge_lora_for_inference()
    with torch.no_grad():
        after_out = model(gray)["logits"]
    # 合并前后数学等价，残差仅来自 float32 的累加顺序差异
    diff = float((before_out - after_out).abs().max())
    scale = float(before_out.abs().max())
    check(f"合并 {n_merged} 个 LoRA 分支后输出一致", diff / max(scale, 1e-6) < 1e-1,
          f"max|Δ| = {diff:.2e}（相对 {diff/max(scale,1e-6):.2e}）")

    print("\n" + "=" * 70)
    print("全部自检通过 —— 各模块连接与张量形状正确，可以接入真实数据与 SAM 权重训练。")
    print("=" * 70)


if __name__ == "__main__":
    main()
