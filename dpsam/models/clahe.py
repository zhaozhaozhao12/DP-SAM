# -*- coding: utf-8 -*-
"""
限制对比度自适应直方图均衡化（CLAHE）—— 论文 2.2 节式 (1) 中的 CLAHE(I_g)
=============================================================================
论文 2.2：金属表面图像普遍存在低对比度、直方图集中、光照不均等特点，
直接用灰度图复制三通道会导致编码器浅层滤波器响应饱和，因此引入 CLAHE
增强弱对比缺陷区域的局部反差。

实现要点（全 torch、可批处理、可在 GPU 上运行）：
  1. 把图像切成 tile×tile 的互不重叠块，逐块统计 256 bin 直方图；
  2. 对直方图做限幅（clip limit），把超出部分均匀回填；
  3. 求累积分布得到“灰度值 → 输出值”的映射表；
  4. 对映射表做双线性插值（grid_sample），消除块间边界效应。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLAHE(nn.Module):
    def __init__(self, clip_limit: float = 2.0, tile_grid_size: int = 8,
                 nbins: int = 256, pmin: float = 0.0, pmax: float = 1.0,
                 internal_norm: bool = True):
        """
        Args:
            internal_norm: 是否在 forward 内部再做一次 min-max。
                默认 True 是历史行为；InputAdapter 现统一传 False——
                外层已按同一 scheme 归一化到 [0,1]，内部再拉伸一次会变成
                训练时不存在的第二次变换。对 minmax 而言内部这次是恒等
                （外层输出恰好充满 [0,1]），故关闭它对原行为**完全无损**，
                却能让「换归一化方案」成为唯一变量。
        """
        super().__init__()
        self.clip_limit = clip_limit
        self.tile = tile_grid_size
        self.nbins = nbins
        self.pmin = pmin
        self.pmax = pmax
        self.internal_norm = internal_norm

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _tile_histograms(self, x: torch.Tensor, H: int, W: int):
        """统计每个 tile 的归一化直方图，返回 [B, nbins, nt_h, nt_w]。"""
        B = x.shape[0]
        # 量化到 [0, nbins-1]；x 为 [B,1,H,W]，先去掉通道维便于构造 one-hot
        xin = x[:, 0]
        q = ((xin - self.pmin) / (self.pmax - self.pmin + 1e-8)).clamp(0, 1)
        q = (q * (self.nbins - 1)).long()

        onehot = F.one_hot(q, self.nbins).permute(0, 3, 1, 2).float()   # [B,nbins,H,W]
        # 平均池化 → 每个 tile 的直方图频率
        hist = F.avg_pool2d(onehot, kernel_size=self.tile, stride=self.tile)
        return hist, q

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, do_norm=None) -> torch.Tensor:
        """
        Args:
            x:       [B, 1, H, W]，取值任意实数（会先归一化到 [0,1]）
            do_norm: 覆盖 self.internal_norm。InputAdapter 传
                     ``do_norm=(norm_scheme == "minmax")``——
                     外层用 min-max 时内部这次是恒等，做不做本应无差别，
                     但实测在直方图 bin 边界上有约 0.003 的舍入差
                     （min-max 后 max 为 1−1e−8，量化到 bin 254 而非 255），
                     会让「换锚点」实验多出一个说不清的变量。故让它严格跟随，
                     使 minmax 下的行为与历史结果**逐位一致**。
        Returns:
            [B, 1, H, W]，与输入同尺寸，取值 [0,1]
        """
        if self.tile <= 0 or self.clip_limit <= 0:
            return x

        B, _, H, W = x.shape
        xin = x
        do = self.internal_norm if do_norm is None else do_norm
        if do:
            lo, hi = xin.amin(dim=(1, 2, 3), keepdim=True), xin.amax(dim=(1, 2, 3), keepdim=True)
            xn = ((xin - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        else:
            # 调用方保证输入已在 [0,1]；只做一次 clamp 兜底
            xn = xin.clamp(0, 1)

        # 补齐到 tile 的整数倍
        pad_h = (self.tile - H % self.tile) % self.tile
        pad_w = (self.tile - W % self.tile) % self.tile
        if pad_h or pad_w:
            xn = F.pad(xn, (0, pad_w, 0, pad_h), mode="replicate")
        Hp, Wp = xn.shape[-2:]
        nt_h, nt_w = Hp // self.tile, Wp // self.tile

        hist, q = self._tile_histograms(xn, Hp, Wp)          # [B,nbins,nt_h,nt_w]
        Bn = hist.shape[0]

        # --- 限幅：直方图单位为“每 bin 的像素数” ---
        n_pix = float(self.tile * self.tile)
        raw_counts = hist * n_pix          # 限幅前的原始直方图（用于判定空 bin）
        counts = raw_counts
        limit = self.clip_limit * n_pix / self.nbins
        excess = (counts - limit).clamp(min=0).sum(dim=1, keepdim=True)  # [B,1,nt_h,nt_w]
        counts = torch.minimum(counts, torch.full_like(counts, limit)) + excess / self.nbins

        # --- 累积分布 → 映射表 ---
        # OpenCV 的做法：记 cdf_min 为“第一个非空 bin 处的累计值”，
        # 映射 = (cdf - cdf_min) / (总像素数 - cdf_min)，再归一化到 [0,1]
        cdf = counts.cumsum(dim=1)                            # [B,nbins,nt_h,nt_w]
        total = cdf[:, -1:]                                   # [B,1,nt_h,nt_w]
        nonempty = (counts > 1e-6) | (raw_counts > 1e-6)       # 限幅前/后任一非空
        first_idx = nonempty.float().argmax(dim=1, keepdim=True)   # [B,1,nt_h,nt_w]
        cdf_min = torch.gather(cdf, 1, first_idx)             # 第一个非空 bin 的 cdf
        denom = (total - cdf_min).clamp(min=1e-8)
        mapping = ((cdf - cdf_min) / denom).clamp(0, 1)       # [B,nbins,nt_h,nt_w]

        # --- 跨 tile 双线性插值：把每个像素映射到 tile 网格坐标 ---
        dev = x.device
        ys = torch.arange(Hp, device=dev, dtype=torch.float32)
        xs = torch.arange(Wp, device=dev, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        # 像素在 tile 网格中的连续坐标（以 tile 中心为整数格点）
        u = (gx + 0.5) / self.tile - 0.5
        v = (gy + 0.5) / self.tile - 0.5
        if nt_w > 1:
            u = 2.0 * u / (nt_w - 1) - 1.0
        else:
            u = u * 0.0
        if nt_h > 1:
            v = 2.0 * v / (nt_h - 1) - 1.0
        else:
            v = v * 0.0
        grid = torch.stack([u, v], dim=-1).unsqueeze(0).expand(Bn, -1, -1, -1)

        interp = F.grid_sample(mapping, grid, mode="bilinear",
                               padding_mode="border", align_corners=True)  # [B,nbins,Hp,Wp]

        # q 已在补齐后的坐标下统计，直接按量化值查表即可
        out = torch.gather(interp, 1, q[:, None])                # [B,1,Hp,Wp]
        if pad_h or pad_w:
            out = out[:, :, :H, :W]
        return out


# ---------------------------------------------------------------------------
# Scharr 梯度幅值：式 (1) 中的 Grad(I_g)，用于显式引入边缘先验
# ---------------------------------------------------------------------------
SCHARR_X = torch.tensor([[-3.0, 0.0, 3.0],
                         [-10.0, 0.0, 10.0],
                         [-3.0, 0.0, 3.0]]) / 32.0
SCHARR_Y = SCHARR_X.t().clone()


class ScharrGradient(nn.Module):
    """Scharr 算子求梯度幅值，比 Sobel 对各向异性边缘更敏感，适合细长划痕。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("kx", SCHARR_X.view(1, 1, 3, 3))
        self.register_buffer("ky", SCHARR_Y.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 先做一次轻微高斯平滑，抑制孤立噪声点
        xs = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        gx = F.conv2d(xs, self.kx, padding=1)
        gy = F.conv2d(xs, self.ky, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        # 逐样本归一化到 [0,1]，保证不同成像条件下的尺度一致
        m = mag.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
        return mag / m
