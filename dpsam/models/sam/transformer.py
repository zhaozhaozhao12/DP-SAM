# -*- coding: utf-8 -*-
"""
双向注意力 Transformer（SAM 掩膜解码器的核心）
=============================================================================
论文 1.2 节：掩膜解码器采用双向注意力 Transformer，在提示令牌与图像嵌入之间
交替执行“令牌→图像”与“图像→令牌”的交叉注意力。

2.5 节的 MSG-Decoder 保留该交互机制，输出承载全局缺陷语义的掩膜令牌 t_m，
并由此生成式 (7) 的各尺度通道门控 g_i = σ(W_{g,i} t_m + b_{g,i})。
"""

import torch
import torch.nn as nn


class Attention(nn.Module):
    """SAM 版多头注意力（query 维可与 kv 维不同，支持降采样率）。"""

    def __init__(self, embedding_dim: int, num_heads: int, downsample_rate: int = 1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        assert self.internal_dim % num_heads == 0, "num_heads 必须整除 internal_dim"

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

    @staticmethod
    def _separate_heads(x: torch.Tensor, num_heads: int):
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)                       # [B, heads, N, C/heads]

    @staticmethod
    def _recombine_heads(x: torch.Tensor):
        b, n_heads, n_tokens, c_per = x.shape
        return x.transpose(1, 2).reshape(b, n_tokens, n_heads * c_per)

    def forward(self, q, k, v):
        q = self._separate_heads(self.q_proj(q), self.num_heads)
        k = self._separate_heads(self.k_proj(k), self.num_heads)
        v = self._separate_heads(self.v_proj(v), self.num_heads)

        _, _, _, c_per = q.shape
        attn = q @ k.permute(0, 1, 3, 2)               # [B, heads, Nq, Nk]
        attn = attn / (c_per ** 0.5)
        attn = torch.softmax(attn, dim=-1)

        out = attn @ v                                  # [B, heads, Nq, C/heads]
        return self.out_proj(self._recombine_heads(out))


class TwoWayAttentionBlock(nn.Module):
    """
    一个双向注意力块，包含四个子层：
      1) 稀疏提示令牌自注意力
      2) 令牌 → 图像 的交叉注意力（让提示汇聚图像信息）
      3) 逐令牌 MLP
      4) 图像 → 令牌 的交叉注意力（把提示信息回注到图像特征）
    子层 4 输出的图像特征将被 MSG-Decoder 取走做门控融合。
    """

    def __init__(self, embedding_dim: int, num_heads: int, mlp_dim: int = 2048,
                 activation=nn.ReLU, attention_downsample_rate: int = 2,
                 skip_first_layer_pe: bool = False):
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        self.cross_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim), activation(),
            nn.Linear(mlp_dim, embedding_dim),
        )
        self.norm3 = nn.LayerNorm(embedding_dim)

        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate)

        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(self, queries, keys, query_pe, key_pe):
        # ---- 1) 提示令牌自注意力 ----
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            queries = self.self_attn(q=q, k=q, v=queries)
        queries = self.norm1(queries)

        # ---- 2) 令牌 → 图像 交叉注意力 ----
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        # ---- 3) 逐令牌 MLP ----
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        # ---- 4) 图像 → 令牌 交叉注意力 ----
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys


class TwoWayTransformer(nn.Module):
    def __init__(self, depth: int = 2, embedding_dim: int = 256,
                 num_heads: int = 8, mlp_dim: int = 2048,
                 activation=nn.ReLU, attention_downsample_rate: int = 2):
        super().__init__()
        self.depth = depth
        self.layers = nn.ModuleList([
            TwoWayAttentionBlock(
                embedding_dim=embedding_dim, num_heads=num_heads, mlp_dim=mlp_dim,
                activation=activation,
                attention_downsample_rate=attention_downsample_rate,
                skip_first_layer_pe=(i == 0),
            )
            for i in range(depth)
        ])
        self.final_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(self, image_embedding, image_pe, point_embedding):
        """
        Args:
            image_embedding: [B, C, H, W] 图像嵌入
            image_pe:        [B, C, H, W] 与图像同形的稠密位置编码
            point_embedding: [B, Nt, C]   稀疏提示令牌（含 iou/mask token）
        Returns:
            queries: [B, Nt, C]      更新后的稀疏提示令牌
            keys:    [B, H*W, C]     更新后的图像特征（MSG-Decoder 的融合来源）
        """
        B, C, H, W = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)   # [B, HW, C]
        image_pe = image_pe.flatten(2).permute(0, 2, 1)

        queries, keys = point_embedding, image_embedding
        for layer in self.layers:
            queries, keys = layer(queries, keys, point_embedding, image_pe)

        # 最后一次令牌 → 图像 注意力：让掩膜令牌再度汇聚图像证据
        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)
        return queries, keys
