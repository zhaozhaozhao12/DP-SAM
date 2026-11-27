# -*- coding: utf-8 -*-
"""
输入自适应层（论文 2.2 / 式 1）
=============================================================================
    X' = BN( Conv_{1×1}( [ I_g ; CLAHE(I_g) ; Grad(I_g) ] ) )

设计目标（对应论文 2.2）：
    · 通道对齐：工业相机多为单通道灰度图，SAM 期望三通道 RGB 输入；
    · 分布对齐：金属表面图像低对比度、直方图集中、光照不均，
                直接沿通道复制三次会让编码器浅层滤波器响应饱和；
    · 先验注入：CLAHE 强化弱对比缺陷的局部反差，Scharr 梯度图显式提供边缘先验，
                对细长划痕/裂纹尤为关键。
参数量仅数十个（1×1 卷积 3→3 + BN），却承担了“域对齐”的全部职责，
是表 6 消融方案 B 相对基线 A 的唯一增益来源。
"""

import torch
import torch.nn as nn

from .clahe import CLAHE, ScharrGradient
from .high_freq_branch import HighFrequencyBranch


# ---------------------------------------------------------------------------
# 逐样本归一化：锚点的选择（P-2）
# ---------------------------------------------------------------------------
# 原实现一律用 min-max。P-2a 的诊断显示，min-max 的锚点恰好是 **saturating clip
# 作用的同一个位置**：欠曝光把 min 顶到 0，过曝光把 max 顶到 255。于是归一化区间
# 本身被退化改写，非饱和像素的**相对**灰度整体漂移——即使这些像素一个比特都没丢。
#
# NEU-Seg test，n=200，与干净图归一化结果的平均绝对误差（× 为相对 min-max 的倍数）：
#
#     δ        minmax   p1p99    p5p95    meanstd   medmad
#     -0.15    0.0230   0.58×    0.48×    0.11×     0.20×
#     -0.30    0.0416   0.60×    0.48×    0.12×     0.20×
#     +0.30    0.0993   0.67×    0.53×    0.19×     0.50×
#     +0.45    0.1920   0.68×    0.47×    0.17×     0.35×
#
# 即：换成对饱和鲁棒的锚点，可把照度引入的表征扭曲压掉 5~9 倍。
# 这条路径**免训练**，且是 DP-SAM 独有（CNN 基线没有这一步逐样本归一化）。
NORM_SCHEMES = ("minmax", "p1p99", "p5p95", "meanstd", "medmad")


def _quantile(x, q):
    """逐样本分位数；x 为 [B,1,H,W]，返回同形状的可广播张量。"""
    flat = x.flatten(1)
    k = int(round(q * (flat.shape[1] - 1)))
    return flat.kthvalue(k + 1, dim=1, keepdim=True).values.view(x.shape[0], 1, 1, 1)


def normalize(x, scheme="minmax"):
    """逐样本归一化到 [0,1]。scheme 见 NORM_SCHEMES。"""
    if scheme == "minmax":
        lo = x.amin(dim=(1, 2, 3), keepdim=True)
        hi = x.amax(dim=(1, 2, 3), keepdim=True)
    elif scheme == "p1p99":
        lo, hi = _quantile(x, 0.01), _quantile(x, 0.99)
    elif scheme == "p5p95":
        lo, hi = _quantile(x, 0.05), _quantile(x, 0.95)
    elif scheme == "meanstd":
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        sd = x.std(dim=(1, 2, 3), keepdim=True) + 1e-8
        lo, hi = mu - 3.0 * sd, mu + 3.0 * sd
    elif scheme == "medmad":
        med = x.flatten(1).median(dim=1, keepdim=True).values.view(x.shape[0], 1, 1, 1)
        mad = (x - med).abs().flatten(1).median(dim=1, keepdim=True).values
        mad = mad.view(x.shape[0], 1, 1, 1) + 1e-8
        lo, hi = med - 3.0 * 1.4826 * mad, med + 3.0 * 1.4826 * mad
    else:
        raise ValueError(f"未知归一化方案 {scheme}，可选：{NORM_SCHEMES}")
    return ((x - lo) / (hi - lo + 1e-8)).clamp(0, 1)


class InputAdapter(nn.Module):
    def __init__(self, cfg, hfb_cfg=None):
        """
        Args:
            cfg:     configs.default.InputAdapterCfg
            hfb_cfg: configs.default.HFBCfg；None 表示不挂载高频支路（默认行为）
        """
        super().__init__()
        self.enabled = cfg.enabled
        self.use_clahe = cfg.use_clahe
        self.use_grad = cfg.use_grad
        self.norm_scheme = getattr(cfg, "norm_scheme", "minmax")

        # 外层已按同一 scheme 归一化到 [0,1] 后，CLAHE 内部若再 min-max 一次，
        # 就变成了第二次拉伸——对 minmax 是恒等（已充满 [0,1]），
        # 对其余 scheme 则是额外的、训练时不存在的变化。故统一关掉，
        # 使「换归一化方案」成为唯一变量。
        self.clahe = CLAHE(clip_limit=cfg.clahe_clip, tile_grid_size=cfg.clahe_tile,
                           internal_norm=False)
        self.grad = ScharrGradient()

        # 高频支路：作用于归一化灰度 g 之后、构造三通道之前，
        # 从而与「数据集层面施加固定 unsharp」严格同构（见 high_freq_branch.py）。
        self.hfb = None
        if hfb_cfg is not None and getattr(hfb_cfg, "enabled", False):
            self.hfb = HighFrequencyBranch(
                sigmas=hfb_cfg.sigmas, gamma_init=hfb_cfg.gamma_init,
                mode=hfb_cfg.mode, learn_mix=hfb_cfg.learn_mix)

        # 三通道物理增强图 → SAM 期望的三通道输入
        self.fuse = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        self.norm = nn.BatchNorm2d(3, eps=cfg.norm_eps, momentum=cfg.norm_momentum)

        # 可关闭的分支：消融实验 A（基线）直接走灰度三通道复制
        self._init_weights()

    def _init_weights(self):
        # 初始时让三个通道等权贡献（1/3, 1/3, 1/3），再交给训练自行调整
        with torch.no_grad():
            self.fuse.weight.zero_()
            for c in range(3):
                self.fuse.weight[c, c, 0, 0] = 1.0 / 3.0
            if self.fuse.bias is not None:
                self.fuse.bias.zero_()

    # ------------------------------------------------------------------
    def forward(self, gray: torch.Tensor):
        """
        Args:
            gray: [B, 1, H, W] 单通道灰度图（任意值域，内部会归一化）
        Returns:
            x:     [B, 3, H, W] 供 SAM 编码器使用的三通道张量
            prior: [B, 1, H, W] 边缘先验图，2.5 节解码器会再次拼接使用
        """
        x = gray
        if x.size(1) == 3:
            # 已是三通道（如彩色工业相机）：转灰度后再做物理增强
            g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        else:
            g = x
        # 高频支路必须在 min-max 归一化**之前**作用。
        #
        # 固定 unsharp 是在数据集层面施加的（原始图 → 锐化 → 再归一化），
        # 若把 HFB 放在归一化之后，两条管线的归一化常数就会不同：
        # 实测 60 张真实测试图的输出平均相差 7.7/255（最大 25.8/255）。
        # 那个量级足以让「hfb1 的起点等于固定 unsharp」的说法失效，
        # 进而让「learned 是否超过 fixed」的比较失去共同基准。
        if self.enabled and self.hfb is not None:
            g = self.hfb(g)

        g = normalize(g, self.norm_scheme)

        if not self.enabled:
            # 消融 A：退化为最朴素的灰度三通道复制（HFB 同样不生效，
            # 以保持消融 A「仅灰度复制」的语义）
            return g.repeat(1, 3, 1, 1), None

        ch0 = g
        # 内部二次归一化只在 minmax 下开启：外层用 min-max 时它恒等（历史行为），
        # 其余方案下开启会引入训练时不存在的一次额外拉伸。
        ch1 = (self.clahe(g, do_norm=(self.norm_scheme == "minmax"))
               if self.use_clahe else g)
        ch2 = self.grad(g) if self.use_grad else g

        x = self.norm(self.fuse(torch.cat([ch0, ch1, ch2], dim=1)))
        prior = ch2.detach() if self.use_grad else None
        return x, prior

    # ------------------------------------------------------------------
    @torch.no_grad()
    def debug_channels(self, gray: torch.Tensor):
        """返回 [I_g, CLAHE, Grad] 三通道，便于可视化检查增强效果。"""
        lo, hi = gray.amin(dim=(1, 2, 3), keepdim=True), gray.amax(dim=(1, 2, 3), keepdim=True)
        g = ((gray - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        return torch.cat([g, self.clahe(g), self.grad(g)], dim=1)
