# -*- coding: utf-8 -*-
"""检查点读写：只保存可训练部分 + 训练状态，节省磁盘（LoRA 增量很小）。

新增：支持保存/加载 EMA shadow weights，以便验证时复现最佳指标。
"""

import os
import torch


def save_checkpoint(path: str, model: torch.nn.Module, optimizer=None,
                    scheduler=None, epoch: int = 0, metrics: dict = None,
                    cfg_dict: dict = None, ema_state: dict = None):
    """保存检查点，可选包含 EMA 状态。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "metrics": metrics or {},
        "cfg": cfg_dict or {},
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if ema_state is not None:
        state["ema"] = ema_state
    torch.save(state, path)
    return path


def load_checkpoint(path: str, model: torch.nn.Module, optimizer=None,
                    scheduler=None, ema=None, map_location="cpu", strict: bool = True):
    """加载检查点，可选恢复 EMA 状态。"""
    ckpt = torch.load(path, map_location=map_location)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=strict)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if ema is not None and "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    return {
        "epoch": ckpt.get("epoch", 0),
        "metrics": ckpt.get("metrics", {}),
        "cfg": ckpt.get("cfg", {}),
        "missing": list(missing),
        "unexpected": list(unexpected),
    }
