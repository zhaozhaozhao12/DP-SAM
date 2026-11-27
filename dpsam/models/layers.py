# -*- coding: utf-8 -*-
"""轻量卷积组件。

式 (14) 给出了深度可分离卷积相对标准卷积的加速比：
    R = (k²·Cin·Cout) / (k²·Cin + Cin·Cout) = 1 / (1/Cout + 1/k²)
当 k=3、Cout 较大时约为 1/8 ~ 1/9 —— 这是 DPG 与 MSG-Decoder 采用
深度可分离卷积的理论依据（论文 2.7 节）。
"""

import torch
import torch.nn as nn


class ConvBnAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=None,
                 act=True, bias=False):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=bias),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True) if act else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积 = 逐通道卷积 + 1×1 逐点卷积。"""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=None,
                 act=True, bias=False):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_ch, in_ch, kernel_size, stride, padding,
                      groups=in_ch, bias=bias),
            nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=bias),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ConvTransposeBnAct(nn.Module):
    """转置卷积上采样块（MSG-Decoder 的两级上采样）。"""

    def __init__(self, in_ch, out_ch, scale=2, depthwise=False, act=True):
        super().__init__()
        conv_fn = DepthwiseSeparableConv if depthwise else ConvBnAct
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=scale, stride=scale, bias=False),
            *([nn.BatchNorm2d(out_ch)]),
            *([] if depthwise else []),
        )
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        # 上采样后接一次深度可分离/标准卷积做特征重整
        self.refine = conv_fn(out_ch, out_ch, 3, 1, act=True)

    def forward(self, x):
        x = self.act(self.norm(self.block[0](x)))
        return self.refine(x)
