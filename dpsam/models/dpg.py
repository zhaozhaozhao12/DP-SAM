# -*- coding: utf-8 -*-
"""
缺陷提示自动生成模块 DPG（论文 2.4 / 式 4、5、6）
=============================================================================
核心思想：先以极低成本预测缺陷的粗略位置，再转化为 SAM 可接受的提示形式，
从而替代人工点击/框选，使 SAM 由交互式模型转变为全自动端到端缺陷分割模型。

式 (4) 显著性预测：
    从编码器第 {L/4, L/2, 3L/4, L} 层抽取特征 → 1×1 卷积统一通道 → 逐元素相加得 F_agg
    S = σ( Conv_{3×3}( DWConv_{3×3}( Conv_{1×1}( F_agg ) ) ) )

式 (5) 自适应阈值：
    τ = μ_S + λ·σ_S

稀疏点采样策略（论文 2.4）：
    仅取全局最大响应点 → 多缺陷场景遗漏次要目标；
    随机采样 → 易落入噪声区域；
    本文：候选集上做贪心式最远点抑制采样 —— 每次选“当前显著性最高且
    与已选点集最小距离 > 抑制半径 ρ”的像素，直到选出 N_p 个前景点。
    背景点同理，在 S < μ_S - λ·σ_S 的区域采样 N_n 个，为解码器提供负样本约束。

式 (6) 监督： L_DPG = L_BCE(S, down(M_gt)) + L_Dice(S, down(M_gt))
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DepthwiseSeparableConv


class SaliencyHead(nn.Module):
    """式 (4)：三层轻量卷积头，输出单通道缺陷显著性图 S ∈ (0,1)^{He×We}。

    采用深度可分离卷积（式 14），参数量与计算量均约为标准卷积的 1/9。
    """

    def __init__(self, in_ch: int, hidden_ch: int = 64, depthwise: bool = True):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, hidden_ch, kernel_size=1, bias=False)
        conv_mid = (DepthwiseSeparableConv(hidden_ch, hidden_ch, 3)
                    if depthwise else
                    nn.Sequential(nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1, bias=False),
                                  nn.ReLU(inplace=True)))
        self.mid = conv_mid
        self.out = nn.Conv2d(hidden_ch, 1, kernel_size=3, padding=1, bias=True)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem(f), inplace=True)
        x = self.mid(x)
        return torch.sigmoid(self.out(x))                 # 式 (4) 的 σ


class DPG(nn.Module):
    """Defect Prompt Generation —— 自动生成稠密掩膜提示与稀疏点提示。"""

    def __init__(self, cfg, encoder_dim: int = 768, num_layers: int = 12,
                 encoder_grid: int = 64, image_size: int = 1024):
        """
        Args:
            cfg:           configs.default.DPGCfg
            encoder_dim:   SAM 编码器 token 维度（ViT-B 为 768）
            num_layers:    Transformer 块数 L
            encoder_grid:  编码器输出网格边长（1024/16 = 64）
            image_size:    送入编码器的输入分辨率，用于把网格坐标换算回像素坐标
        """
        super().__init__()
        self.enabled = cfg.enabled
        self.lam = cfg.lam                                # 式 (5) 的 λ
        self.n_pos = cfg.num_pos_points                   # N_p
        self.n_neg = cfg.num_neg_points                   # N_n
        self.radius = cfg.suppress_radius                 # ρ（单位：编码器网格）
        self.use_dense = cfg.use_dense_prompt
        self.use_sparse = cfg.use_sparse_prompt
        self.dense_thresh = cfg.dense_thresh
        self.image_size = image_size
        self.encoder_grid = encoder_grid

        # 论文 2.4：聚合层 = {L/4, L/2, 3L/4, L}
        if cfg.agg_layers is None:
            self.agg_layers = tuple(
                max(1, round(num_layers * k)) for k in (0.25, 0.5, 0.75, 1.0)
            )
        else:
            self.agg_layers = tuple(cfg.agg_layers)

        # 逐层 1×1 卷积：把 768 维 token 特征统一到 head_channels 后相加
        self.proj = nn.ModuleList([
            nn.Conv2d(encoder_dim, cfg.head_channels, kernel_size=1, bias=False)
            for _ in self.agg_layers
        ])
        self.norm = nn.BatchNorm2d(cfg.head_channels)
        self.head = SaliencyHead(cfg.head_channels, cfg.hidden_channels, depthwise=True)

    # ------------------------------------------------------------------
    def aggregate(self, feats: dict) -> torch.Tensor:
        """式 (4) 前半段：多层特征 → 统一通道 → 逐元素相加 → F_agg"""
        assert feats, "DPG 需要编码器中间层特征，请检查 return_layers 设置"
        out = None
        for conv, l in zip(self.proj, self.agg_layers):
            f = feats[l]                                   # [B, H, W, C] token 空间
            f = f.permute(0, 3, 1, 2).contiguous()         # → [B, C, H, W]
            f = conv(f)
            out = f if out is None else out + f
        return F.relu(self.norm(out), inplace=True)

    # ------------------------------------------------------------------
    def forward(self, feats: dict, image_size: Optional[int] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple]]:
        """
        Args:
            feats:      编码器中间层特征 {层号: [B,H,W,C]}
            image_size: 当前输入分辨率（默认用构造时的值）
        Returns:
            saliency: [B, 1, He, We] 显著性图 S
            dense:    [B, 1, 4He, 4We] 稠密掩膜提示（None 表示未启用）
            points:   (coords [B, Np+Nn, 2], labels [B, Np+Nn]) 或 None
        """
        img_size = image_size or self.image_size
        S = self.head(self.aggregate(feats))               # 式 (4)

        dense = None
        if self.enabled and self.use_dense:
            # 论文 2.4：稠密掩膜提示直接取 S 经双线性插值后的结果。
            # SAM 的提示编码器要求稠密提示为图像嵌入的 4 倍分辨率，故上采样 4 倍。
            dense = F.interpolate(S, scale_factor=4, mode="bilinear", align_corners=False)
            # 送入提示编码器前做软二值化，使其更接近“掩膜提示”的语义
            dense = torch.sigmoid((dense - self.dense_thresh) * 10.0)

        points = None
        if self.enabled and self.use_sparse:
            points = self.sample_points(S, img_size)

        return S, dense, points

    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_points(self, S: torch.Tensor, image_size: int):
        """
        基于式 (5) 自适应阈值 + 空间抑制的贪心最远点采样。

        注意：点坐标的选择是离散采样操作，不可导；显著性头 S 的梯度主要经由
        稠密掩膜提示与式 (6) 的 L_DPG 回传，这是本模块能被训练起来的关键路径。
        """
        B, _, He, We = S.shape
        dev = S.device
        coords_list, labels_list = [], []

        # 网格坐标 → 像素坐标的比例（提示编码器按输入分辨率做归一化）
        scale = image_size / float(He)

        flat = S.flatten(1)                                     # [B, He*We]
        mu = flat.mean(dim=1, keepdim=True)
        sd = flat.std(dim=1, keepdim=True)
        tau_pos = mu + self.lam * sd                            # 式 (5) τ
        tau_neg = mu - self.lam * sd

        for b in range(B):
            sb = flat[b]
            sel_c, sel_l = [], []
            for label, n, cand in ((1, self.n_pos, sb > tau_pos[b]),
                                   (0, self.n_neg, sb < tau_neg[b])):
                picked = self._greedy_suppress(sb, cand, He, We, n)
                if not picked:
                    # 候选耗尽（如整幅图无缺陷）→ 退化为全局最值点，标记为无效
                    idx = torch.argmax(sb) if label == 1 else torch.argmin(sb)
                    picked = [(int(idx.item()), False)]
                # 候选不足 n 个时用“无效点”补齐，保证批内张量形状一致
                while len(picked) < n:
                    picked.append((picked[-1][0], False))
                for idx, valid in picked:
                    y, x = divmod(idx, We)
                    # 取像素中心，换算回输入分辨率坐标系
                    sel_c.append([(x + 0.5) * scale, (y + 0.5) * scale])
                    sel_l.append(label if valid else -1)
            coords_list.append(sel_c)
            labels_list.append(sel_l)

        coords = torch.tensor(coords_list, dtype=torch.float32, device=dev)
        labels = torch.tensor(labels_list, dtype=torch.long, device=dev)
        return coords, labels

    # ------------------------------------------------------------------
    def _greedy_suppress(self, sb, cand, He, We, n):
        """
        贪心式最远点抑制采样：
            每次选取“当前显著性最高且与已选点集最小距离 > ρ”的像素。
        Args:
            sb:   [He*We] 展平的显著性
            cand: [He*We] bool 候选掩码
            n:    需要选出的点数
        Returns:
            [(flat_index, valid), ...]
        """
        if n <= 0 or not cand.any():
            return []
        ys = torch.arange(He, device=sb.device).float().view(-1, 1).expand(He, We).reshape(-1)
        xs = torch.arange(We, device=sb.device).float().view(1, -1).expand(He, We).reshape(-1)

        blocked = ~cand                                        # 不可选区域
        out = []
        for _ in range(n):
            score = sb.masked_fill(blocked, float("-inf"))
            if not torch.isfinite(score).any():
                break
            idx = int(torch.argmax(score).item())
            out.append((idx, True))
            d2 = (xs - xs[idx]) ** 2 + (ys - ys[idx]) ** 2
            blocked = blocked | (d2 <= self.radius ** 2)       # 空间抑制半径 ρ
        return out

    # ------------------------------------------------------------------
    @torch.no_grad()
    def grid_points_for_vis(self, points):
        """把采样结果换算回编码器网格坐标，便于在显著性图上画出提示点。"""
        if points is None:
            return None
        coords, labels = points
        scale = self.encoder_grid / float(self.image_size)
        g = coords.detach().cpu().numpy() * scale
        pos = g[0][labels[0].cpu().numpy() == 1]
        neg = g[0][labels[0].cpu().numpy() == 0]
        return pos, neg
