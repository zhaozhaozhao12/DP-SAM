# -*- coding: utf-8 -*-
"""
训练引擎（对齐论文 3.2 实验设置 + 85% mIoU 目标优化）
=============================================================================
核心改进（vs 原版）：
    1. 集成 EMA（指数移动平均），验证时自动切换 shadow model
    2. 学习率 lr=1e-3、warmup=5、weight_decay=5e-4（论文默认值）
    3. 支持梯度裁剪 grad_clip（首 epoch cudnn benchmark 期间防止梯度爆炸）
    4. 自动计算类频率并传入损失函数用于动态 Focal α
    5. 每轮记录 train_loss / mIoU / Dice / BIoU / HD95 / per-class IoU

工程侧优化（详见 dpsam/utils/accel.py）：
-----------------------------------------------------------------------------
· 自动混合精度（CUDA 用 fp16，CPU 用 bf16，数值更稳）
· channels_last 内存格式 + TF32 + cuDNN benchmark
· 梯度累积（accum_steps）：显存不足时可等效放大批量
· 每轮记录耗时与显存峰值，训练结束写出 history.json
"""

import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..losses.composite import DPSAMLoss
from ..metrics.seg_metrics import format_metrics
from ..utils.accel import (autocast, make_grad_scaler, memory_summary,
                           peak_memory_mb, recommended_amp_dtype,
                           reset_peak_memory, setup_acceleration,
                           select_device, to_channels_last)
from ..utils.checkpoint import save_checkpoint
from ..utils.misc import AverageMeter, ensure_dir, set_seed
from .ema import EMA
from .evaluator import evaluate


def build_optimizer(model: nn.Module, cfg):
    """只对 requires_grad=True 的参数建立优化器状态（冻结主干不占显存）。
    使用 AdamW，初始学习率 lr，权重衰减 weight_decay。

    分组学习率（全参数微调对照 A1 用）：
        当 cfg.lr_backbone_scale != 1.0 时，视觉主干编码器单独成组，
        学习率为 lr * lr_backbone_scale，其余可训练模块保持 lr。
    """
    scale = float(getattr(cfg, "lr_backbone_scale", 1.0))
    backbone = getattr(model, "image_encoder", None)

    if backbone is None or scale == 1.0:
        params = [p for p in model.parameters() if p.requires_grad]
        assert params, "没有任何可训练参数，请检查冻结策略"
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    bb_ids = {id(p) for p in backbone.parameters()}
    bb, head = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (bb if id(p) in bb_ids else head).append(p)
    assert bb or head, "没有任何可训练参数，请检查冻结策略"
    n_bb = sum(p.numel() for p in bb) / 1e6
    n_hd = sum(p.numel() for p in head) / 1e6
    print(f"[Optim] 分组 lr：主干 {cfg.lr * scale:.2e}（{n_bb:.2f} M） | "
          f"其余 {cfg.lr:.2e}（{n_hd:.2f} M）")
    return torch.optim.AdamW(
        [{"params": bb, "lr": cfg.lr * scale},
         {"params": head, "lr": cfg.lr}],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )


def build_scheduler(optimizer, cfg, total_epochs: int):
    """余弦退火 + 线性预热。前 warmup_epochs 轮线性升温，之后余弦衰减到 min_lr。"""
    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / max(cfg.warmup_epochs, 1)
        prog = (epoch - cfg.warmup_epochs) / max(total_epochs - cfg.warmup_epochs, 1)
        prog = min(max(prog, 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return cfg.min_lr / cfg.lr + (1.0 - cfg.min_lr / cfg.lr) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_class_freq(train_loader: DataLoader, num_classes: int, device) -> torch.Tensor:
    """统计训练集各类别像素占比，用于动态 Focal α 计算。
    Returns:
        class_freq: [num_classes]，各像素占比（背景+缺陷类），归一化和为1
    """
    from collections import Counter
    total_pixels = 0
    class_counts = Counter()
    n_batches = 0
    for batch in train_loader:
        masks = batch["mask"]  # [B, H, W]
        valid = masks != 255
        for c in range(num_classes):
            class_counts[c] += (masks == c).sum().item()
        total_pixels += valid.sum().item()
        n_batches += 1
        if n_batches >= 100:  # 取前100个batch足够估计
            break
    freq = torch.tensor(
        [class_counts.get(c, 0) / total_pixels for c in range(num_classes)],
        dtype=torch.float32, device=device
    )
    print(f"[ClassFreq] 类频率: {dict(class_counts)}，"
          f"总像素={total_pixels}，有效批次={n_batches}")
    return freq


class Trainer:
    """DP-SAM 训练器：负责优化器/调度/AMP/EMA/早停/检查点与训练历史记录。"""

    def __init__(self, model, cfg, class_names=None, device=None):
        self.model = model
        self.cfg = cfg
        self.tcfg = cfg.train
        self.class_names = class_names

        # ---- 设备与全局加速开关 ----
        self.device = device or select_device(getattr(self.tcfg, "device", "auto"))
        setup_acceleration(self.device, verbose=True)
        self.model.to(self.device)
        to_channels_last(self.model, self.device)

        # ---- 损失函数 ----
        self.criterion = DPSAMLoss(cfg.loss, num_classes=model.num_classes)

        # ---- 分组：全参数微调时把视觉主干单独成组 ----
        self.optimizer = build_optimizer(model, self.tcfg)

        # ---- 可选的 Transformer block 梯度检查点（显存不足时启用）----
        if getattr(self.tcfg, "grad_checkpoint", False):
            self._enable_grad_checkpoint()

        # ---- 混合精度：CUDA 用 fp16，CPU 用 bf16 ----
        self.amp_dtype = recommended_amp_dtype(self.device)
        self.use_amp = self.tcfg.amp and self.device.type in ("cuda", "cpu")
        self.scaler = make_grad_scaler(self.use_amp, self.device.type)

        # ---- 梯度累积 ----
        self.accum_steps = max(1, int(getattr(self.tcfg, "accum_steps", 1)))

        # ---- EMA（指数移动平均）----
        self.ema = None
        if getattr(self.tcfg, "use_ema", False):
            self.ema = EMA(
                model,
                decay=getattr(self.tcfg, "ema_decay", 0.999),
                start_epoch=getattr(self.tcfg, "ema_start_epoch", 3),
            )
            print(f"[EMA] 已启用：decay={self.ema.decay}, start_epoch={self.ema.start_epoch}")

        self.save_dir = ensure_dir(self.tcfg.save_dir)
        self.best_miou = -1.0
        self.history = []

    # ------------------------------------------------------------------
    def _enable_grad_checkpoint(self):
        """对 SAM 编码器的每个 Transformer block 启用 torch.utils.checkpoint。

        用一次额外的前向重计算换取显存：激活值不再全部驻留，
        代价是约 30% 的额外计算时间。仅在 8 GB 显存跑全参数微调时使用。
        """
        import torch.utils.checkpoint as cp

        enc = getattr(self.model, "image_encoder", None)
        if enc is None or not hasattr(enc, "blocks"):
            print("[GradCKPT] 未找到 image_encoder.blocks，跳过")
            return
        for blk in enc.blocks:
            blk._gc_orig_forward = blk.forward

            def make_forward(original):
                def _forward(x):
                    if self.model.training and x.requires_grad:
                        return cp.checkpoint(original, x, use_reentrant=False)
                    return original(x)
                return _forward

            blk.forward = make_forward(blk._gc_orig_forward)
        print(f"[GradCKPT] 已对 {len(enc.blocks)} 个 Transformer block 启用梯度检查点")

    # ------------------------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        """执行完整训练流程，返回逐轮历史（含指标、耗时、显存峰值）。"""
        set_seed(self.tcfg.seed)
        epochs = self.tcfg.epochs
        scheduler = build_scheduler(self.optimizer, self.tcfg, epochs)
        reset_peak_memory(self.device)
        no_improve = 0
        t_start = time.time()

        # ---- 计算类频率并传入损失函数（用于动态 Focal α）----
        class_freq = compute_class_freq(train_loader, self.model.num_classes, self.device)
        self.criterion.set_class_freq(class_freq)

        print(f"[Train] 共 {epochs} 轮，批大小 {self.tcfg.batch_size}"
              f"×累积 {self.accum_steps}，AMP={self.use_amp}({str(self.amp_dtype)})"
              f"{' + EMA' if self.ema else ''}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            loss_meter = AverageMeter()
            self.model.train()

            n_iter = len(train_loader)
            for it, batch in enumerate(train_loader, 1):
                # 仅在累积窗口末尾或最后一个 batch 真正更新参数
                do_step = (it % self.accum_steps == 0) or (it == n_iter)
                loss_dict = self.train_step(batch, do_step=do_step)
                loss_meter.update(loss_dict["total"].item(), batch["image"].shape[0])

                if it % self.tcfg.log_interval == 0:
                    extra = (f" tversky {loss_dict['tversky']:.3f}"
                             if "tversky" in loss_dict else "")
                    print(f"  Epoch[{epoch:03d}] {it:04d}/{n_iter} "
                          f"loss {loss_meter.avg:.4f} "
                          f"(focal {loss_dict['focal']:.3f} dice {loss_dict['dice']:.3f} "
                          f"bnd {loss_dict['boundary']:.3f} dpg {loss_dict['dpg']:.3f}{extra})")

            scheduler.step()

            # ---- EMA 更新（每个 epoch 结束后）----
            if self.ema is not None:
                self.ema.update()

            dt = time.time() - t0
            log = {"epoch": epoch, "lr": scheduler.get_last_lr()[0],
                   "train_loss": loss_meter.avg, "epoch_time_s": round(dt, 2),
                   "peak_mem_mb": round(peak_memory_mb(self.device), 1)}

            # ---- 验证与检查点 ----
            if epoch % self.tcfg.val_interval == 0 and val_loader is not None:
                t_eval = time.time()
                # EMA 模式：用 shadow model 验证
                # 注意：start_epoch 之前 shadow 从未更新（仍是初始快照），
                # 此时用 shadow 验证会导致所有早期 epoch 评估同一组初始权重，
                # 指标完全冻结。因此仅当 EMA 已开始更新后才切换到 shadow。
                ema_active = (self.ema is not None
                              and self.ema.epoch > self.ema.start_epoch)
                if ema_active:
                    self.ema.apply_shadow()
                    metrics = evaluate(self.model, val_loader, self.cfg,
                                       class_names=self.class_names, device=self.device)
                    self.ema.restore()
                else:
                    metrics = evaluate(self.model, val_loader, self.cfg,
                                       class_names=self.class_names, device=self.device)
                log["eval_time_s"] = round(time.time() - t_eval, 2)
                log.update(metrics)

                is_best = metrics["mIoU"] > self.best_miou
                if is_best:
                    self.best_miou = metrics["mIoU"]
                    no_improve = 0
                    save_checkpoint(os.path.join(self.save_dir, "best.pth"),
                                    self.model, self.optimizer, scheduler,
                                    epoch, metrics, self.cfg.to_dict(),
                                    ema_state=self.ema.state_dict() if self.ema else None)
                else:
                    no_improve += 1

                print(f"[Epoch {epoch:03d}] {dt:.0f}s loss {loss_meter.avg:.4f} | "
                      f"{format_metrics(metrics, self.class_names)}"
                      f"{'  <- best' if is_best else ''}")
            else:
                print(f"[Epoch {epoch:03d}] {dt:.0f}s loss {loss_meter.avg:.4f}")

            self.history.append(log)

            if no_improve >= self.tcfg.early_stop_patience:
                print(f"[EarlyStop] 连续 {no_improve} 轮无提升，提前结束训练。")
                break

        log_total = {
            "epochs_trained": len(self.history),
            "best_mIoU": self.best_miou,
            "total_time_s": round(time.time() - t_start, 1),
            "peak_mem_mb": round(peak_memory_mb(self.device), 1),
            "memory": memory_summary(self.device),
            "history": self.history,
        }
        with open(os.path.join(self.save_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(log_total, f, ensure_ascii=False, indent=2)

        print(f"[Train] 完成，最佳验证 mIoU = {self.best_miou:.2f}，"
              f"总耗时 {log_total['total_time_s']:.0f}s，{log_total['memory']}")
        return self.history

    # ------------------------------------------------------------------
    def train_step(self, batch, do_step: bool = True) -> dict:
        """单步前向 + 反向；do_step=False 时只累积梯度，不更新参数。"""
        images = batch["image"].to(self.device, non_blocking=True)
        masks = batch["mask"].to(self.device, non_blocking=True)

        with autocast(self.use_amp, self.device.type, self.amp_dtype):
            out = self.model(images, target_size=masks.shape[-2:])
            losses = self.criterion(out["logits"], masks, out.get("saliency"))
            # 梯度累积时先归一化，保证与大批量的梯度量级一致
            loss = losses["total"] / self.accum_steps

        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        if do_step:
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            if self.use_amp:
                # 梯度裁剪必须在 unscale_ 之后，否则缩放后的梯度会导致裁剪阈值失真
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, self.tcfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable, self.tcfg.grad_clip)
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        return losses
