# -*- coding: utf-8 -*-
"""
多尺度门控轻量解码器 MSG-Decoder（论文 2.5 / 式 7、8、9）
=============================================================================
论文动机：SAM 原生掩膜解码器输出分辨率仅为输入的 1/4，且面向通用物体设计，
对细长缺陷（划痕、裂纹）的边界刻画不足。本文保留其双向注意力交互机制，
重构解码路径。

式 (7) 通道门控（由承载全局缺陷语义的掩膜令牌动态生成）：
    g_i = σ( W_{g,i} · t_m + b_{g,i} ) ∈ (0,1)^C

式 (8) 跨尺度门控融合（抑制冗余背景响应）：
    F_fuse = E_img + Σ_{i=1..3} g_i ⊙ P_i
    传统做法直接相加/拼接易引入背景纹理噪声；门控机制可依据当前缺陷形态
    自适应调节各尺度贡献：细长划痕 → 增强浅层高分辨率特征；
                        大面积补丁 → 增强深层语义特征。

式 (9) 动态卷积核生成掩膜：
    M_pred = Upsample( w_dyn ⊗ F_up )
    融合特征经两级转置卷积上采样至输入分辨率的 1/2，
    再与输入自适应层输出的边缘先验图拼接，由掩膜令牌映射出的动态核做逐点卷积。
"""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DepthwiseSeparableConv
from .sam.transformer import TwoWayTransformer


class MSGDecoder(nn.Module):
    def __init__(self, cfg, transformer_dim: int = 256,
                 num_multimask_outputs: int = 4,       # = 类别数 C（含背景）
                 encoder_dim: int = 768,
                 encoder_grid: int = 64,
                 image_size: int = 1024,
                 fuse_layers: Sequence[int] = (4, 8, 12),
                 use_edge_prior: bool = True,
                 depthwise: bool = True,
                 num_upsample_stages: Optional[int] = None):
        """
        Args:
            num_multimask_outputs: 掩膜令牌数量，本文设为类别数 C，
                                   每个令牌对应一类缺陷并生成其动态核。
        """
        super().__init__()
        self.enabled = cfg.enabled                     # 表 6 消融 E
        self.transformer_dim = transformer_dim
        self.num_mask_tokens = num_multimask_outputs
        self.fuse_layers = tuple(fuse_layers)
        self.use_edge_prior = use_edge_prior
        self.encoder_grid = encoder_grid
        self.image_size = image_size

        # ---- 双向注意力（保留 SAM 的提示—图像交互机制，论文 1.2 节）----
        self.transformer = TwoWayTransformer(
            depth=cfg.transformer_depth, embedding_dim=transformer_dim,
            num_heads=cfg.transformer_num_heads, mlp_dim=cfg.transformer_mlp_dim,
        )

        # ---- 可学习令牌：1 个 IoU 令牌 + C 个掩膜令牌 ----
        self.iou_token = nn.Embedding(1, transformer_dim)
        self.mask_tokens = nn.Embedding(num_multimask_outputs, transformer_dim)

        # ---- 式 (7)(8)：多尺度门控融合 ----
        # 旁路特征 P_i 的通道投影（768 → fuse_channels）
        self.side_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(encoder_dim, cfg.fuse_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(cfg.fuse_channels),
                nn.ReLU(inplace=True),
            )
            for _ in self.fuse_layers
        ])
        # 每个尺度一组门控参数：g_i = σ(W_{g,i} t_m + b_{g,i})
        # 门控权重最终广播乘到 P_i 上；为便于广播，令 gate_out_ch == fuse_channels
        gate_out_ch = cfg.fuse_channels
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(transformer_dim, gate_out_ch), nn.Sigmoid())
            for _ in self.fuse_layers
        ])
        # 先对 transformer 输出 E_img 做通道投影，使其与旁路特征同维，
        # 再执行式 (8) 的跨尺度门控融合
        self.proj_E = nn.Sequential(
            nn.Conv2d(transformer_dim, cfg.fuse_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(cfg.fuse_channels),
            nn.ReLU(inplace=True),
        )
        self.fuse_out = nn.Sequential(
            DepthwiseSeparableConv(cfg.fuse_channels, cfg.fuse_channels, 3, act=False)
            if depthwise else nn.Conv2d(cfg.fuse_channels, cfg.fuse_channels, 3, padding=1),
            nn.BatchNorm2d(cfg.fuse_channels),
            nn.ReLU(inplace=True),
        )

        # ---- 式 (9)：两级（默认自动推到 H/2）转置卷积上采样 ----
        # 编码器网格为 H/16，升到 H/2 需要 log2(8) = 3 级 ×2。
        # 若要严格对应论文文字的“两级转置卷积”，把 num_upsample_stages 设为 2
        # （此时到达 H/4，最终仍由后面的双线性上采样恢复到 H）。
        if num_upsample_stages is None:
            num_upsample_stages = max(1, int(torch.tensor(image_size / 2 / encoder_grid)
                                             .log2().round().item()))
        self.num_upsample_stages = int(num_upsample_stages)

        up_ch = max(cfg.fuse_channels // (2 ** 0), 64)
        stages, ch = [], cfg.fuse_channels
        for s in range(self.num_upsample_stages):
            nxt = max(up_ch // (2 ** (s + 1)), 32) if s < self.num_upsample_stages - 1 else 64
            stages.append(
                nn.Sequential(
                    nn.ConvTranspose2d(ch, nxt, kernel_size=2, stride=2, bias=False),
                    nn.BatchNorm2d(nxt),
                    nn.ReLU(inplace=True),
                    DepthwiseSeparableConv(nxt, nxt, 3, act=True) if depthwise
                    else nn.Sequential(nn.Conv2d(nxt, nxt, 3, padding=1), nn.ReLU(inplace=True)),
                )
            )
            ch = nxt
        self.upsample = nn.ModuleList(stages)
        self.dyn_channels = ch + (1 if use_edge_prior else 0)

        # ---- 动态卷积核：掩膜令牌 → MLP → 逐点卷积核 w_dyn ----
        self.hypernets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(transformer_dim, transformer_dim), nn.ReLU(inplace=True),
                nn.Linear(transformer_dim, transformer_dim), nn.ReLU(inplace=True),
                nn.Linear(transformer_dim, self.dyn_channels),   # w_dyn
            )
            for _ in range(num_multimask_outputs)
        ])
        # IoU 质量预测头（SAM 的 mask quality 分支，用于多候选掩膜排序）
        self.iou_pred_head = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim // 2), nn.ReLU(inplace=True),
            nn.Linear(transformer_dim // 2, num_multimask_outputs),
        )

    # ------------------------------------------------------------------
    def forward(self, image_embeddings: torch.Tensor, dense_pe: torch.Tensor,
                sparse_prompt_embeddings: torch.Tensor, dense_prompt: Optional[torch.Tensor],
                side_feats: Dict[int, torch.Tensor],
                edge_prior: Optional[torch.Tensor] = None,
                target_size: Optional[Tuple[int, int]] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Args:
            image_embeddings:        [B, 256, 64, 64] 编码器输出（已加稠密提示）
            dense_pe:                [B, 256, 64, 64] 稠密位置编码
            sparse_prompt_embeddings:[B, Nt, 256]     点提示嵌入
            dense_prompt:            DPG 的稠密掩膜提示嵌入（已下采样到 64×64）
            side_feats:              {层号: [B,H,W,C]} 编码器旁路特征
            edge_prior:              [B,1,H,W] 输入自适应层输出的 Scharr 边缘先验
            target_size:             最终输出分辨率 (H, W)
        Returns:
            masks: [B, C, H, W] 逐类 logits
            iou_pred: [B, C]
            aux: dict，含门控权重等调试信息
        """
        B, C, He, We = image_embeddings.shape
        if dense_prompt is not None:
            # 论文 1.2：稠密提示经卷积下采样后与图像嵌入相加
            image_embeddings = image_embeddings + dense_prompt

        # ---- 拼接令牌：[IoU 令牌; 掩膜令牌; 点提示嵌入] ----
        out_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        out_tokens = out_tokens.unsqueeze(0).expand(B, -1, -1)
        tokens = torch.cat([out_tokens, sparse_prompt_embeddings], dim=1)

        # ---- 双向注意力交互（论文 1.2 节的机制，在 2.5 节被保留）----
        hs, src = self.transformer(image_embeddings, dense_pe, tokens)
        iou_token_out = hs[:, 0, :]                            # [B, 256]
        mask_tokens_out = hs[:, 1:1 + self.num_mask_tokens, :] # [B, C, 256]

        # 式 (7) 的 t_m：掩膜令牌承载全局缺陷语义，取平均作为门控条件
        t_m = mask_tokens_out.mean(dim=1)                      # [B, 256]

        # ---- 式 (8) 跨尺度门控融合 ----
        E = src.transpose(1, 2).view(B, C, He, We)             # keys → [B,256,64,64]
        if self.enabled:
            fused = self.proj_E(E)                             # 投影到 fuse_channels
            gates = []
            for conv, gate, layer in zip(self.side_convs, self.gates, self.fuse_layers):
                if layer not in side_feats:
                    continue
                p = side_feats[layer].permute(0, 3, 1, 2).contiguous()   # [B,768,64,64]
                if p.shape[-2:] != (He, We):
                    p = F.interpolate(p, size=(He, We), mode="bilinear", align_corners=False)
                p = conv(p)                                    # P_i
                g = gate(t_m).view(B, -1, 1, 1)                # 式 (7) g_i
                gates.append(g.detach().mean().item())
                fused = fused + g * p                          # 式 (8) 加权累加
            fused = self.fuse_out(fused)
        else:
            fused = self.proj_E(E)
            gates = []

        # ---- 式 (9) 上采样 + 边缘先验拼接 ----
        x = fused
        for up in self.upsample:
            x = up(x)
        if self.enabled and self.use_edge_prior:
            if edge_prior is None:
                edge = torch.zeros((B, 1, x.shape[-2], x.shape[-1]),
                                   device=x.device, dtype=x.dtype)
            else:
                edge = F.interpolate(edge_prior, size=x.shape[-2:],
                                     mode="bilinear", align_corners=False)
            x = torch.cat([x, edge], dim=1)

        # ---- 动态卷积核：M_pred = Upsample( w_dyn ⊗ F_up ) ----
        # w_dyn 由掩膜令牌经 MLP 映射得到，对 F_up 做逐点（1×1）卷积。
        # 数学上等价于逐样本逐类的加权求和，用 einsum 表达最清晰：
        #     mask[b,t,h,w] = Σ_k w_dyn[b,t,k] · F_up[b,k,h,w]
        kernels = torch.stack([hn(mask_tokens_out[:, i, :])
                               for i, hn in enumerate(self.hypernets)], dim=1)  # [B,C,K]
        Hh, Ww = x.shape[-2], x.shape[-1]
        # 通道数不一致时（如未拼接边缘先验）做一次投影兜底
        if x.shape[1] != kernels.shape[-1]:
            x = F.conv2d(x, torch.eye(kernels.shape[-1], x.shape[1],
                                      device=x.device, dtype=x.dtype).view(
                              kernels.shape[-1], x.shape[1], 1, 1))
        masks = torch.einsum("btk,bkhw->bthw", kernels, x)      # [B,C,Hh,Ww]

        if target_size is not None and target_size != (Hh, Ww):
            masks = F.interpolate(masks, size=target_size, mode="bilinear",
                                  align_corners=False)

        iou_pred = self.iou_pred_head(iou_token_out)           # [B, C]
        aux = {"gate_mean": gates, "mask_tokens": mask_tokens_out, "fused": fused}
        return masks, iou_pred, aux
