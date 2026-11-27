# -*- coding: utf-8 -*-
"""
可学习高频支路 HFB（阶段 3 · P-3）
=============================================================================
动机（来自阶段 2 的 I_prep 全条件扫描，NEU-Seg 7 模型 × 57 条件）
-----------------------------------------------------------------------------
固定非锐化掩膜  I' = I + a·(I − GaussianBlur(I))  前置在输入上之后：

    · DP-SAM       56/57 个条件为正增益，干净图 +1.67，信息破坏族均值 +2.09；
    · DeepLabV3-R50 1/46 为正，均值 −2.51（加性噪声族 −3.88）。

即：对输入端的高频增强存在**模型特异性的正响应**，且该响应无法用外部滤波器
在 CNN 上复现。但固定 unsharp 是**无条件的**——它对每一张图、每一个像素施加
完全相同的增强量。本节把它换成可学习的模块，检验：

    H3‴  让模型自己学「何时、何地、增强多少」，能否显著超过固定 unsharp
          的 +1.67 mIoU？

若在干净图上都不能超过固定 unsharp，那么引入该模块就没有价值，
结论应如实写成负面结果——这正是设置该判据的原因。

结构（参数量 ~14，作用在 InputAdapter 归一化后的灰度图上）
-----------------------------------------------------------------------------
    r   = Σ_k  w_k · ( g − GaussianBlur_{σ_k}(g) )    多尺度高频残差，核固定无参数
    h   = Conv_{3×3}(r)                                可学习空域调制
    g'  = clip( g + gate ⊙ h, 0, 1 )                  门控残差

三种等价/退化情形使得对照可以严格对齐：
    · gate 初值 0            → 恒等映射，等价于原 DP-SAM（75.36）
    · gate 初值 1，Conv 为恒等核，w = [0,1,0]（σ=1.2）
                             → 等价于固定 unsharp a=1.0（77.03）
    · 训练后                 → 待判定

其中 σ=1.2 与 `dpsam/data/corruptions.py::unsharp` 的高斯核一致，
保证「固定 vs 可学习」的唯一差别是参数是否参与优化。

位置（为何放在 InputAdapter 内部、且必须在 min-max 归一化之前）
-----------------------------------------------------------------------------
固定 unsharp 是在**数据集层面**作用于原始灰度图，因此 CLAHE 通道与 Scharr
梯度通道看到的都已是锐化后的图。要与之严格对齐，HFB 必须作用在
构造三通道之前，使 ch0 / ch1 / ch2 三者一致地继承增强结果。

更关键的是**归一化顺序**：固定 unsharp 的链路是「原始图 → 锐化 → min-max」，
若把 HFB 放在 min-max 之后，链路就变成「原始图 → min-max → 锐化」，
两者只差归一化常数，实测在 60 张真实测试图上平均相差 7.7/255
（最大 25.8/255）——足以让「起点等于固定 unsharp」的说法失效。
因此 HFB 置于 min-max 之前，`--check-equiv` 会把这条断言锁死。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel(sigma: float, device=None, dtype=torch.float32):
    """构造 2D 高斯核 [1,1,k,k]，k = 2·ceil(3σ)+1。"""
    k = int(2 * math.ceil(3.0 * sigma) + 1)
    ax = torch.arange(k, device=device, dtype=dtype) - (k - 1) / 2.0
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    ker = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma * sigma))
    return (ker / ker.sum()).view(1, 1, k, k)


class HighFrequencyBranch(nn.Module):
    """可学习高频支路。

    Args:
        sigmas:      多尺度高斯核标准差；默认中间值 1.2 与固定 unsharp 对齐
        gamma_init:  门控初值。0 = 恒等（等价原模型）；1 = 等价固定 unsharp a=1
        mode:        "scalar" 单一可学习标量 | "spatial" 由 g 预测逐像素门
        learn_mix:   是否让多尺度混合权重 w 参与优化
    """

    def __init__(self, sigmas=(0.8, 1.2, 2.4), gamma_init: float = 0.0,
                 mode: str = "scalar", learn_mix: bool = True):
        super().__init__()
        self.sigmas = tuple(float(s) for s in sigmas)
        self.mode = mode
        self.enabled = True

        # 用索引而非 σ 值做 buffer 名：σ 含小数点，作为模块属性名不安全
        for i, s in enumerate(self.sigmas):
            self.register_buffer(f"ker_{i}", _gaussian_kernel(s), persistent=False)

        # 多尺度混合权重：默认只用 σ=1.2，与固定 unsharp 完全对齐
        w = torch.zeros(len(self.sigmas))
        w[len(self.sigmas) // 2] = 1.0
        if learn_mix:
            self.mix = nn.Parameter(w.clone())
        else:
            self.register_buffer("mix", w.clone())

        # 3×3 卷积初始化为恒等映射：起点即「纯高频残差」，不给模型额外扰动
        self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 1, 1] = 1.0

        # 门控
        if mode == "spatial":
            self.gate_conv = nn.Conv2d(1, 1, kernel_size=1, bias=True)
            with torch.no_grad():
                self.gate_conv.weight.zero_()
                # sigmoid(b) = 目标初值；为书写清晰这里直接存初值再取 logit
                gi = float(gamma_init)
                gi = min(max(gi, 1e-4), 1 - 1e-4)
                self.gate_conv.bias.fill_(math.log(gi / (1 - gi)))
            self.gamma = None
        else:
            self.gamma = nn.Parameter(torch.tensor([float(gamma_init)]))
            self.gate_conv = None

    # ------------------------------------------------------------------
    def _kernels(self):
        return [getattr(self, f"ker_{i}") for i in range(len(self.sigmas))]

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g: [B, 1, H, W] 已归一化到 [0,1] 的灰度图
        Returns:
            g': 同形状，高频增强后的灰度图
        """
        if not self.enabled:
            return g

        hf = None
        for k, ker in enumerate(self._kernels()):
            ker = ker.to(device=g.device, dtype=g.dtype)
            # 边缘复制而非零填充：零填充会让边界出现虚假的高频残差
            p = ker.shape[-1] // 2
            lo = F.conv2d(F.pad(g, (p, p, p, p), mode="replicate"), ker)
            d = g - lo
            hf = d * self.mix[k] if hf is None else hf + d * self.mix[k]

        h = self.conv(hf)
        if self.mode == "spatial":
            gate = torch.sigmoid(self.gate_conv(g))
        else:
            gate = self.gamma.to(device=g.device, dtype=g.dtype)
        return (g + gate * h).clamp(0, 1)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def debug_gain(self, g: torch.Tensor):
        """返回 (增强量 h, 门控均值)，便于检查模块究竟学了什么。"""
        hf = None
        for k, ker in enumerate(self._kernels()):
            ker = ker.to(device=g.device, dtype=g.dtype)
            p = ker.shape[-1] // 2
            lo = F.conv2d(F.pad(g, (p, p, p, p), mode="replicate"), ker)
            d = g - lo
            hf = d * self.mix[k] if hf is None else hf + d * self.mix[k]
        h = self.conv(hf)
        gate = (torch.sigmoid(self.gate_conv(g)).mean() if self.mode == "spatial"
                else float(self.gamma.item()))
        return h, gate
