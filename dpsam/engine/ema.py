# -*- coding: utf-8 -*-
"""
EMA（Exponential Moving Average，指数移动平均）模块
=============================================================================
核心思想：维护模型权重的滑动平均 shadow_params，在验证/推理时使用 shadow model
而非训练中的实时参数。这是分割任务的标配技术，通常可提升 mIoU 1~3% 并降低
验证指标的波动。

使用方式：
    ema = EMA(model, decay=0.999)
    for epoch in range(epochs):
        trainer.fit(...)          # 正常训练
        ema.update()              # 每个 epoch 结束后更新 shadow
        ...
        ema.apply_shadow()        # 验证前切换到 shadow model
        metrics = evaluate(...)
        ema.restore()             # 恢复回训练模型

论文参考：
    · Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization",
      UAI 2018.（SWA）
    · Tarvainen & Valpola, "Mean teachers are better role models", 2017.（Teacher-Student）
"""

import torch
import torch.nn as nn


class EMA:
    """Exponential Moving Average 的模型权重维护器。

    Args:
        model:          当前训练中的模型（主模型）
        decay:          衰减系数，典型值 0.999；越大说明越依赖历史均值
        start_epoch:    从第几个 epoch 开始更新（0=立即开始）
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, start_epoch: int = 0):
        self.model = model
        self.decay = decay
        self.start_epoch = start_epoch
        self.epoch = 0
        # 浅拷贝主模型的所有参数（含梯度）到 shadow
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._device = next(model.parameters()).device

    def update(self) -> None:
        """在每个 epoch 结束后调用，用当前主模型参数更新 shadow。"""
        self.epoch += 1
        if self.epoch <= self.start_epoch:
            return
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                # shadow = decay * shadow + (1 - decay) * current
                self.shadow[k] = self.decay * self.shadow[k] + (1.0 - self.decay) * v.detach()

    def apply_shadow(self) -> None:
        """将 shadow weights 加载到主模型（用于验证/推理）。"""
        # 保存当前训练权重（以便 restore 时恢复）
        if not hasattr(self, '_train_state'):
            self._train_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.shadow, strict=True)

    def restore(self) -> None:
        """恢复主模型为训练时的实时参数（返回训练状态）。"""
        if hasattr(self, '_train_state'):
            self.model.load_state_dict(self._train_state, strict=True)

    def state_dict(self) -> dict:
        """序列化：连同主模型一起保存/加载检查点。"""
        return {
            "decay": self.decay,
            "start_epoch": self.start_epoch,
            "epoch": self.epoch,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict) -> None:
        """反序列化：从检查点恢复 EMA 状态。"""
        self.decay = state.get("decay", self.decay)
        self.start_epoch = state.get("start_epoch", self.start_epoch)
        self.epoch = state.get("epoch", 0)
        self.shadow = state.get("shadow", self.shadow)
