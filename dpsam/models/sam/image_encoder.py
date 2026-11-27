# -*- coding: utf-8 -*-
"""
SAM 图像编码器（ViT-B，经 MAE 预训练）
=============================================================================
论文 1.2 节：图像编码器为经掩膜自编码预训练的 ViT，输入缩放至 1024×1024，
输出 64×64 的图像嵌入；ViT-H 约 632 M 参数，本文选用 ViT-B（约 91 M）。

本实现与官方 SAM 的 state_dict 键名完全一致，可直接加载官方权重：
    image_encoder.patch_embed.proj.weight
    image_encoder.pos_embed
    image_encoder.blocks.{i}.{norm1,attn.{qkv,proj,rel_pos_h,rel_pos_w},norm2,mlp.*}
    image_encoder.neck.{0,1,2,3}.*

相比官方实现增加的能力：
    1) forward 可返回指定层的中间特征（DPG 的式 4 与 MSG-Decoder 的旁路 P_i 需要）；
    2) 提供 named_lora_targets()，便于 2.3 节按“查询/值投影”定位注入点。
"""

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import LayerNorm2d, MLPBlock, window_partition, window_unpartition


# ---------------------------------------------------------------------------
# 注意力：带解耦二维相对位置编码的多头自注意力
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    """多头自注意力 + 可分解相对位置偏置（SAM 原实现）。

    相对位置编码把注意力打分加上 rel_h、rel_w 两项，
    使模型对平移更鲁棒，也是加载官方 SAM 权重所必需的结构。

    关键：rel_pos 的参数尺寸需要根据「窗口还是全局」分别初始化
        · 窗口注意力（window_size > 0）：rel_pos 长度 = 2*window - 1
        · 全局注意力（window_size = 0）：rel_pos 长度 = 2*img_grid - 1
    这与官方 SAM 实现一致 —— 若全用 input_size = (img_grid, img_grid)，
    在非 1024 分辨率下会导致 25 个 global 层 rel_pos 形状不匹配而加载失败。
    """

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True,
                 use_rel_pos: bool = False, input_size: Optional[Tuple[int, int]] = None,
                 rel_pos_size: Optional[Tuple[int, int]] = None):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 这里三个投影矩阵是 2.3 节 LoRA 的注入目标：
        #   qkv 打包了 W_q / W_k / W_v，LoRA 注入时会拆成独立的 q_proj / v_proj
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            assert input_size is not None, "use_rel_pos 需要提供 input_size"
            # rel_pos 形状：「想要」的长度。
            # - 窗口注意力：window 维度（保证加载 SAM 官方 (2*W-1) 权重）
            # - 全局注意力：grid 维度（保证加载 SAM 官方 (2*64-1) 权重，1024 输入）
            # 运行时 get_rel_pos() 会把 rel_pos 双向插值到 query/key 实际尺寸。
            h, w = rel_pos_size if rel_pos_size is not None else input_size
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * h - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * w - 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)

        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(
                attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W)
            )

        attn = attn.softmax(dim=-1)
        x = (attn @ v).view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4)
        x = x.reshape(B, H, W, -1)
        return self.proj(x)


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    """按查询/键的相对距离取相对位置表，不足时插值。"""
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(attn, q, rel_pos_h, rel_pos_w, q_size, k_size):
    """把高度、宽度两个方向的相对位置偏置加到注意力打分上（可分解形式）。"""
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)

    attn = (attn.view(B, q_h, q_w, k_h, k_w)
                + rel_h[:, :, :, :, None]
                + rel_w[:, :, :, None, :]).view(B, q_h * q_w, k_h * k_w)
    return attn


# ---------------------------------------------------------------------------
# Transformer 块（LoRA 的注入宿主）
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """标准 ViT 块：LN -> Attention -> 残差 -> LN -> MLP -> 残差。

    2.3 节只在 self.attn 的 q / v 投影上注入 LoRA，k / o 保持冻结。
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 use_rel_pos: bool = False, window_size: int = 0,
                 input_size: Optional[Tuple[int, int]] = None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        # 窗口层用窗口尺寸做 rel_pos（保证加载官方 (2W-1) 权重），
        # 全局层用 grid 尺寸做 rel_pos（保证加载官方 (2G-1) 权重），
        # 这两个尺寸构造 attention，见 Attention 注释。
        att_rel_pos_size = (window_size, window_size) if window_size > 0 else input_size
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              use_rel_pos=use_rel_pos, input_size=input_size,
                              rel_pos_size=att_rel_pos_size)
        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(dim, int(dim * mlp_ratio), act=act_layer)

        self.window_size = window_size
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        # 窗口注意力：仅在 window_size > 0 的层启用（SAM 为降低计算量）
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


# ---------------------------------------------------------------------------
# 图像编码器
# ---------------------------------------------------------------------------
class ImageEncoderViT(nn.Module):
    def __init__(self, img_size: int = 1024, patch_size: int = 16, in_chans: int = 3,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12,
                 mlp_ratio: float = 4.0, out_chans: int = 256, qkv_bias: bool = True,
                 norm_layer=nn.LayerNorm, act_layer=nn.GELU, use_abs_pos: bool = True,
                 use_rel_pos: bool = True, window_size: int = 14,
                 global_attn_indexes: Sequence[int] = ()):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        # 编码器输出网格边长：1024 / 16 = 64（论文 1.2 节）
        self.grid_size = img_size // patch_size

        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size),
            in_chans=in_chans, embed_dim=embed_dim,
        )

        self.pos_embed = None
        if use_abs_pos:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.grid_size, self.grid_size, embed_dim)
            )

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, norm_layer=norm_layer, act_layer=act_layer,
                use_rel_pos=use_rel_pos,
                window_size=window_size if i not in global_attn_indexes else 0,
                input_size=(self.grid_size, self.grid_size),
            )
            self.blocks.append(block)

        # Neck：把 768 维 token 特征还原为 256 通道的 64×64 特征图
        self.neck = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False),
            LayerNorm2d(out_chans),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_chans),
        )

    def forward(self, x: torch.Tensor,
                return_layers: Optional[Sequence[int]] = None):
        """
        Args:
            x: [B, 3, H, W]，已由输入自适应层处理
            return_layers: 需要返回中间 token 特征的层号（1-based），
                           例如论文 2.4 的 (L/4, L/2, 3L/4, L)
        Returns:
            feat:  [B, out_chans, H/16, W/16]  neck 输出（即图像嵌入 E_img）
            feats: dict{层号: [B, H/16, W/16, embed_dim]}，仅包含 return_layers
        """
        x = self.patch_embed(x)                       # [B, 64, 64, 768]
        if self.pos_embed is not None:
            x = x + self._interp_pos_embed(x.shape[1], x.shape[2])

        want = set(return_layers or [])
        feats = {}
        for i, blk in enumerate(self.blocks, start=1):
            x = blk(x)
            if i in want:
                feats[i] = x                          # 停留在 token 空间 [B,H,W,C]

        # [B, H, W, C] -> [B, C, H, W] -> neck
        feat = self.neck(x.permute(0, 3, 1, 2).contiguous())
        return feat, feats

    def _interp_pos_embed(self, h: int, w: int) -> torch.Tensor:
        """输入分辨率与预训练不一致时插值绝对位置编码。"""
        if (h, w) == (self.grid_size, self.grid_size):
            return self.pos_embed
        return F.interpolate(
            self.pos_embed.permute(0, 3, 1, 2), size=(h, w), mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1)

    def block_feature(self, feats: dict, layer: int) -> torch.Tensor:
        """取出某一层的 token 特征并转成 [B,C,H,W]，供 DPG / 解码器使用。"""
        x = feats[layer]                              # [B,H,W,C]
        return x.permute(0, 3, 1, 2).contiguous()


class PatchEmbed(nn.Module):
    """用卷积实现的图像分块嵌入（等价于 16×16 的 linear projection）。"""

    def __init__(self, kernel_size=(16, 16), stride=(16, 16), padding=(0, 0),
                 in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size,
                              stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, H/p, W/p, C]
        return self.proj(x).permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# 权重加载：兼容官方 SAM checkpoint（sam_vit_b_01ec64.pth）
# ---------------------------------------------------------------------------
def load_sam_image_encoder_weights(encoder: ImageEncoderViT, ckpt_path: str,
                                   prefix_candidates=("image_encoder.", ""),
                                   verbose: bool = True) -> dict:
    """从官方 SAM 权重文件加载图像编码器。

    官方 ckpt 中的键形如 'image_encoder.blocks.0.attn.rel_pos_h'，
    本函数自动尝试多种前缀，并容忍 pos_embed / rel_pos 尺寸不匹配。

    关于「尺寸不匹配」的说明
    ---------------------------------------------------------------------
    SAM 的 rel_pos 表在窗口层和全局层分别取 (2W-1) 和 (2G-1)，
    其中 W = window_size，G = img_size // patch_size（grid）。
    因此当且仅当 model 的 image_size == 1024（G=64 → 2G-1=127）时，
    rel_pos 形状才能与官方权重完全一致；其它分辨率下能加载主干的
    qkv / MLP / LayerNorm 等大部分参数，但 global 层的 rel_pos 仍
    会按形状不匹配被跳过。运行时 SAM 的 get_rel_pos 会自动插值，
    所以「不完整加载」并不影响前向 / 反向功能，只是相对位置偏置
    的初始化从零开始，未充分利用预训练知识。
    """
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    own = encoder.state_dict()
    loaded, skipped = 0, []
    for prefix in prefix_candidates:
        cand = {}
        for k, v in state.items():
            if not k.startswith(prefix):
                continue
            k2 = k[len(prefix):]
            if k2 in own:
                cand[k2] = v
        if not cand:
            continue
        # 先收集需要跳过的键，避免迭代时修改字典
        skip_keys = []
        for k2, v in cand.items():
            if own[k2].shape != v.shape:
                skipped.append((k2, tuple(own[k2].shape), tuple(v.shape)))
                skip_keys.append(k2)
        for k2 in skip_keys:
            del cand[k2]
        missing = encoder.load_state_dict(cand, strict=False)
        loaded = len(cand)
        if verbose:
            print(f"[SAM] 以前缀 '{prefix or '<无>'}' 载入 {loaded} / {len(own)} 个张量")
        break

    if verbose and skipped:
        print(f"[SAM] 形状不匹配而跳过 {len(skipped)} 个张量，例如 {skipped[:3]}")
    return {"loaded": loaded, "skipped": skipped}
