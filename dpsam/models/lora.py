# -*- coding: utf-8 -*-
"""
低秩适配 LoRA（论文 2.3 / 式 2、式 3）
=============================================================================
式 (2)：  h = W0·x + ΔW·x = W0·x + (α / r)·B·A·x
    · A ∈ R^{r×k} 采用零均值高斯初始化，B ∈ R^{d×r} 置零；
      因此训练起始时 ΔW = 0，模型输出与预训练基座完全一致，避免初期性能崩塌。
    · 训练完成后可把 (α/r)·B·A 合并回 W0，推理阶段零额外延迟。

插入位置（论文 2.3）：
    多头自注意力含 W_q、W_k、W_v、W_o 四个投影矩阵。本文**仅**在 W_q 与 W_v 上
    注入 LoRA——因为工业缺陷适配的本质是重新定义“何处值得关注”（由查询—键相似度
    决定）与“关注到什么内容”（由值向量决定），W_k 与 W_o 保持冻结，
    在参数量与适配能力之间取得平衡（表 7 的 L1~L4 消融）。

式 (3) 深度递减非对称秩配置：
    r_l = max( r_min , round( r_max · (1 - (l-1)/(L-1))^γ ) )
    依据：浅层提取纹理与边缘等低级特征，领域间差异最大；深层语义抽象特征通用性强。
    该策略把有限参数预算优先分配给浅层（表 7 的 L3/L5/L6 消融）。
"""

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 基础低秩分支
# ---------------------------------------------------------------------------
class LoRALowRank(nn.Module):
    """单个低秩分支：y = (α/r) · B · A · x"""

    def __init__(self, in_features: int, out_features: int, r: int, alpha: float,
                 dropout: float = 0.0):
        super().__init__()
        assert r > 0
        self.r = r
        self.scaling = alpha / r
        # 式 (2)：A 零均值高斯，B 置零
        self.A = nn.Parameter(torch.empty(r, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_features]
        h = F.linear(self.drop(x), self.A)          # [..., r]
        h = F.linear(h, self.B)                     # [..., out_features]
        return self.scaling * h

    def delta_weight(self) -> torch.Tensor:
        """返回 ΔW = (α/r)·B·A，用于合并到原权重。"""
        return self.scaling * (self.B @ self.A)     # [out, in]

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha/r={self.scaling:.3f}"


# ---------------------------------------------------------------------------
# 包装器：在已有 Linear 旁并联低秩分支
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """把任意 nn.Linear 包装为带 LoRA 的层（原始权重冻结）。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora = LoRALowRank(base.in_features, base.out_features, r, alpha, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora(x)

    @torch.no_grad()
    def merge(self):
        """把 (α/r)·B·A 合并回 base.weight，之后可删除 lora 分支，推理零开销。"""
        self.base.weight.data += self.lora.delta_weight().to(self.base.weight.dtype)
        return self

    @torch.no_grad()
    def unmerge(self):
        self.base.weight.data -= self.lora.delta_weight().to(self.base.weight.dtype)
        return self


class LoRAPackedQKV(nn.Module):
    """
    SAM 的 qkv 是一个打包的 Linear(dim → 3·dim)，本包装器只在指定切片
    （默认 q 与 v）上叠加低秩分支，k 切片保持纯冻结权重。

    这样既满足论文 2.3“仅适配 W_q 与 W_v”，又能直接复用官方 SAM 的 qkv 权重。
    """

    SLICES = {"q": 0, "k": 1, "v": 2}

    def __init__(self, base: nn.Linear, r: int, alpha: float,
                 targets: Sequence[str] = ("q", "v"), dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dim = base.in_features
        assert base.out_features == 3 * dim, "qkv 线性层的输出维度应为 3×dim"

        self.targets = tuple(t for t in targets if t in self.SLICES and t != "o")
        self.dim = dim
        for t in self.targets:
            self.add_module(f"lora_{t}", LoRALowRank(dim, dim, r, alpha, dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)                                    # [..., 3·dim]
        for t in self.targets:
            s = self.SLICES[t] * self.dim
            e = s + self.dim
            out[..., s:e] = out[..., s:e] + getattr(self, f"lora_{t}")(x)
        return out

    @torch.no_grad()
    def merge(self):
        w = self.base.weight                                  # [3·dim, dim]
        for t in self.targets:
            s = self.SLICES[t] * self.dim
            w.data[s:s + self.dim] += getattr(self, f"lora_{t}").delta_weight().to(w.dtype)
        return self


# ---------------------------------------------------------------------------
# 式 (3)：深度递减非对称秩调度
# ---------------------------------------------------------------------------
def rank_schedule(num_layers: int, r_max: int = 16, r_min: int = 4,
                  gamma: float = 1.0, depth_decay: bool = True) -> Tuple[int, ...]:
    """
    式 (3)： r_l = max( r_min , round( r_max · (1 - (l-1)/(L-1))^γ ) )

    论文取 r_max=16、r_min=4、γ=1.0，L=12 时得到：
        层 1~12 的秩依次为 16,15,13,12,11,9,8,7,5,4,4,4
    —— 浅层拿到更多参数预算，深层压缩到下限。
    """
    if not depth_decay:
        return tuple([r_max] * num_layers)                    # 表 7 的“均匀秩”对照
    ranks = []
    for l in range(1, num_layers + 1):
        decay = (1.0 - (l - 1) / max(num_layers - 1, 1)) ** gamma
        r = int(round(r_max * decay))
        ranks.append(max(r_min, r))
    return tuple(ranks)


def lora_param_budget(embed_dim: int, ranks: Sequence[int], n_targets: int) -> int:
    """估算可训练参数量：每个受适配矩阵 2·r·d（A 与 B 各 r·d）。"""
    return int(sum(2 * r * embed_dim for r in ranks) * n_targets)


# ---------------------------------------------------------------------------
# 注入入口
# ---------------------------------------------------------------------------
def inject_lora_into_encoder(image_encoder: nn.Module, cfg) -> nn.Module:
    """
    在 SAM 图像编码器的多头自注意力上注入 LoRA 分支。

    注意顺序：**必须在加载完官方 SAM 权重之后调用**。
    因为注入会把 blocks.i.attn.qkv 替换为 LoRAPackedQKV，
    state_dict 的键名随之改变（qkv.base.weight / qkv.lora_q.A 等）。

    Args:
        image_encoder: dpsam.models.sam.image_encoder.ImageEncoderViT
        cfg:           configs.default.LoRACfg
    """
    if not cfg.enabled:
        # 仅冻结主干，不做适配（表 6 的 A/B 行）
        for p in image_encoder.parameters():
            p.requires_grad = False
        return image_encoder

    for p in image_encoder.parameters():
        p.requires_grad = False

    blocks = image_encoder.blocks
    L = len(blocks)
    ranks = rank_schedule(L, cfg.r_max, cfg.r_min, cfg.gamma, cfg.depth_decay)
    image_encoder.lora_ranks = ranks

    alpha_of = lambda r: cfg.alpha_scale * r      # 论文 3.2：α = 2r

    for i, blk in enumerate(blocks):
        attn = blk.attn
        r = ranks[i]

        need_packed = [t for t in cfg.target_modules if t in ("q", "k", "v")]
        if need_packed:
            attn.qkv = LoRAPackedQKV(attn.qkv, r=r, alpha=alpha_of(r),
                                     targets=need_packed, dropout=cfg.dropout)
        if "o" in cfg.target_modules:
            attn.proj = LoRALinear(attn.proj, r=r, alpha=alpha_of(r),
                                   dropout=cfg.dropout)

        # 只放开 LoRA 分支的梯度（base 已在包装器内冻结）
        for m in attn.modules():
            if isinstance(m, LoRALowRank):
                for p in m.parameters():
                    p.requires_grad = True

    return image_encoder


@torch.no_grad()
def merge_lora(model: nn.Module):
    """训练结束后把 LoRA 增量合并回原始权重（推理零额外开销）。"""
    n = 0
    for m in model.modules():
        if isinstance(m, (LoRALinear, LoRAPackedQKV)):
            m.merge()
            n += 1
    return n


def lora_state_dict(model: nn.Module):
    """只取出 LoRA 相关参数，便于“一个基座 + 多个任务增量”的轻量分发。"""
    out = {}
    for name, p in model.named_parameters():
        if "lora" in name:
            out[name] = p.detach().cpu()
    return out
