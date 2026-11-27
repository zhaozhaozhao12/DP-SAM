# -*- coding: utf-8 -*-
"""
SAM 提示编码器（论文 1.2 节）
=============================================================================
把稀疏提示（点/框）编码为位置嵌入，把稠密提示（掩膜）卷积下采样后与图像嵌入相加。

2.4 节的 DPG 模块正是为本编码器生产输入：
    - 稠密提示：显著性图 S（式 4）
    - 稀疏提示：自适应阈值 + 最远点抑制采样得到的前景/背景点（式 5）
"""

import numpy as np
import torch
import torch.nn as nn

from .common import LayerNorm2d


class PositionEmbeddingRandom(nn.Module):
    """用随机傅里叶特征实现的二维位置编码（SAM 原实现）。"""

    def __init__(self, num_pos_feats: int = 128, scale: float = None):
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """coords: [..., 2]，取值归一化到 [0,1]"""
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size) -> torch.Tensor:
        h, w = size
        device = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w
        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.permute(2, 0, 1)[None]               # [1, C, H, W]

    def forward_with_coords(self, coords_input, image_size) -> torch.Tensor:
        """把归一化坐标点编码为位置嵌入。coords_input: [B, N, 2]"""
        coords = coords_input.clone().float()
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]
        return self._pe_encoding(coords.to(torch.float))


class PromptEncoder(nn.Module):
    """论文 2.3 节明确：提示编码器的位置编码保持冻结，不参与训练。"""

    def __init__(self, embed_dim: int = 256, image_embedding_size=(64, 64),
                 input_image_size=(1024, 1024), mask_in_chans: int = 16,
                 activation=nn.GELU):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)

        self.num_point_embeddings = 4                  # 正点 / 负点 / 框左上 / 框右下
        point_embeddings = [
            nn.Embedding(1, embed_dim) for _ in range(self.num_point_embeddings)
        ]
        self.point_embeddings = nn.ModuleList(point_embeddings)
        self.not_a_point_embed = nn.Embedding(1, embed_dim)

        self.mask_input_size = (4 * image_embedding_size[0], 4 * image_embedding_size[1])
        # 稠密提示下采样：256×256 → 64×64（两次 stride=2 + 一次 1×1）
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4),
            activation(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans),
            activation(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, embed_dim)

    # ---------------- 稀疏提示 ----------------
    def _embed_points(self, points, labels, pad: bool):
        """points: [B, N, 2]（像素坐标），labels: [B, N]（1 前景 / 0 背景 / -1 填充）"""
        points = points + 0.5                          # 对齐像素中心
        if pad:
            padding_point = torch.zeros((points.shape[0], 1, 2), device=points.device)
            padding_label = -torch.ones((points.shape[0], 1), device=labels.device)
            points = torch.cat([points, padding_point], dim=1)
            labels = torch.cat([labels, padding_label], dim=1)

        point_embedding = self.pe_layer.forward_with_coords(
            points, self.input_image_size)
        point_embedding[labels == -1] = 0.0
        point_embedding[labels == -1] += self.not_a_point_embed.weight
        point_embedding[labels == 0] += self.point_embeddings[1].weight
        point_embedding[labels == 1] += self.point_embeddings[0].weight
        return point_embedding

    # ---------------- 稠密提示 ----------------
    def _embed_masks(self, masks: torch.Tensor) -> torch.Tensor:
        return self.mask_downscaling(masks)

    def get_dense_pe(self) -> torch.Tensor:
        """稠密位置编码 [1, C, He, We]，调用方按批大小 expand。"""
        return self.pe_layer(self.image_embedding_size)

    def forward(self, points=None, masks=None):
        """
        Returns:
            sparse_embeddings: [B, Nt, C]，Nt = 点数(+1 填充)
            dense_embeddings:  [B, C, 64, 64]
        """
        bs = self._get_batch_size(points, masks)
        sparse_embeddings = torch.empty(
            (bs, 0, self.embed_dim), device=self._get_device(points, masks))
        if points is not None:
            coords, labels = points
            sparse_embeddings = torch.cat(
                [sparse_embeddings, self._embed_points(coords, labels, pad=True)], dim=1)

        if masks is not None:
            dense_embeddings = self._embed_masks(masks)
        else:
            dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                bs, -1, self.image_embedding_size[0], self.image_embedding_size[1])
        return sparse_embeddings, dense_embeddings

    # ---------------- 工具 ----------------
    def _get_device(self, points, masks) -> torch.device:
        if points is not None:
            return points[0].device
        return masks.device

    def _get_batch_size(self, points, masks) -> int:
        if points is not None:
            return points[0].shape[0]
        if masks is not None:
            return masks.shape[0]
        raise ValueError("points 与 masks 不能同时为空")
