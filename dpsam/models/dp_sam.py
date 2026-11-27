# -*- coding: utf-8 -*-
"""
DP-SAM 主模型（论文 2.1 整体框架 / 图 1）
=============================================================================
四个组成部分：
    ① InputAdapter  输入自适应层              2.2 / 式 (1)
    ② LoRA + SAM 编码器  LoRA 适配图像编码器  2.3 / 式 (2)(3)
    ③ DPG           缺陷提示自动生成模块      2.4 / 式 (4)(5)(6)
    ④ MSGDecoder    多尺度门控轻量解码器      2.5 / 式 (7)(8)(9)

前向流程：
    灰度图 I_g
      → ① 得到三通道 X' 与边缘先验 Grad(I_g)
      → ② LoRA 适配的 SAM 编码器输出图像嵌入 E_img 与多层旁路特征
      → ③ DPG 由多层特征预测显著性 S，导出稠密掩膜提示与稀疏点提示
      → 提示编码器把 ③ 的提示编码为嵌入（位置编码冻结）
      → ④ 双向注意力交互 + 跨尺度门控融合 + 动态核卷积 → 逐类掩膜 logits

训练策略（论文 2.1）：
    仅输入自适应层、LoRA 分支、DPG 模块与解码器参与梯度更新，
    编码器主干与提示编码器的位置编码保持冻结。
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .input_adapter import InputAdapter
from .lora import inject_lora_into_encoder, merge_lora
from .dpg import DPG
from .msg_decoder import MSGDecoder
from .sam.image_encoder import ImageEncoderViT, load_sam_image_encoder_weights
from .sam.prompt_encoder import PromptEncoder


class DPSAM(nn.Module):
    def __init__(self, cfg, num_classes: int = 4):
        """
        Args:
            cfg:         configs.default.Config
            num_classes: 含背景的类别数 C（NEU-Seg 为 4）
        """
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        s = cfg.sam

        # ---------------- ② SAM 图像编码器 ----------------
        self.image_encoder = ImageEncoderViT(
            img_size=s.image_size, patch_size=s.patch_size, in_chans=3,
            embed_dim=s.embed_dim, depth=s.depth, num_heads=s.num_heads,
            mlp_ratio=s.mlp_dim / s.embed_dim, out_chans=s.out_chans,
            qkv_bias=s.qkv_bias, use_rel_pos=s.use_rel_pos,
            window_size=s.window_size, global_attn_indexes=s.global_attn_indexes,
        )
        grid = s.image_size // s.patch_size

        # 顺序很重要：先加载官方权重，再注入 LoRA
        # （注入会把 blocks.i.attn.qkv 换成 LoRAPackedQKV，键名随之改变）
        if s.checkpoint:
            load_sam_image_encoder_weights(self.image_encoder, s.checkpoint)
        else:
            print("[DP-SAM] 警告：未指定 SAM 预训练权重，编码器为随机初始化，"
                  "该模式仅用于结构自检，不可用于实验。")
        inject_lora_into_encoder(self.image_encoder, cfg.lora)

        # ---------------- ① 输入自适应层 ----------------
        self.input_adapter = InputAdapter(cfg.input_adapter,
                                          getattr(cfg, "hfb", None))

        # ---------------- ③ 缺陷提示自动生成 ----------------
        self.dpg = DPG(cfg.dpg, encoder_dim=s.embed_dim, num_layers=s.depth,
                       encoder_grid=grid, image_size=s.image_size)

        # ---------------- 提示编码器（位置编码冻结）----------------
        self.prompt_encoder = PromptEncoder(
            embed_dim=s.out_chans,
            image_embedding_size=(grid, grid),
            input_image_size=(s.image_size, s.image_size),
        )

        # ---------------- ④ 多尺度门控轻量解码器 ----------------
        self.decoder = MSGDecoder(
            cfg.decoder, transformer_dim=s.out_chans,
            num_multimask_outputs=num_classes, encoder_dim=s.embed_dim,
            encoder_grid=grid, image_size=s.image_size,
            fuse_layers=cfg.decoder.fuse_layers,
            use_edge_prior=cfg.decoder.use_edge_prior,
            depthwise=cfg.decoder.depthwise,
        )

        # DPG 与解码器各自需要编码器哪些层的特征
        self.needed_layers = sorted(
            set(self.dpg.agg_layers) | set(cfg.decoder.fuse_layers) | {s.depth}
        )

        self.freeze_according_to_plan(cfg.train)

    # ------------------------------------------------------------------
    def freeze_according_to_plan(self, tcfg):
        """按论文 2.1 的训练策略设置可训练参数。

        全参数对照（A1）：当 tcfg.train_encoder=True 时解冻 SAM 图像编码器
        全部权重，做端到端微调。此时其余可训练模块的设置保持不变，从而与
        LoRA 方案构成**唯一变量为「编码器适配方式」**的最小改动对照。
        """
        for p in self.parameters():
            p.requires_grad = False

        def _set(module, flag, name):
            if not flag:
                return
            for p in module.parameters():
                p.requires_grad = True
            n = sum(p.numel() for p in module.parameters())
            print(f"[DP-SAM] 可训练模块：{name:<16s} {n/1e6:.3f} M")

        # ---- A1：全参数端到端微调 ----
        if getattr(tcfg, "train_encoder", False):
            _set(self.image_encoder, True, "SAM 编码器(全)")
        _set(self.input_adapter, tcfg.train_input_adapter, "输入自适应层")
        # HFB 的开关单独判定：上一步 train_input_adapter=True 会把整块
        # （含 HFB）一起打开，这里按 train_hfb 显式收敛，避免连带解冻。
        if self.input_adapter.hfb is not None:
            if tcfg.train_hfb:
                _set(self.input_adapter.hfb, True, "高频支路HFB")
            else:
                for p in self.input_adapter.hfb.parameters():
                    p.requires_grad = False
        if tcfg.train_lora:
            cnt = 0
            for n, p in self.image_encoder.named_parameters():
                if "lora" in n:
                    p.requires_grad = True
                    cnt += p.numel()
            if cnt:
                print(f"[DP-SAM] 可训练模块：{'LoRA 分支':<16s} {cnt/1e6:.3f} M")
        _set(self.dpg, tcfg.train_dpg, "DPG 提示生成")
        _set(self.prompt_encoder, tcfg.train_prompt_encoder, "提示编码器")
        _set(self.decoder, tcfg.train_decoder, "MSG 解码器")

    # ------------------------------------------------------------------
    def forward(self, gray: torch.Tensor, target_size: Tuple[int, int] = None
                ) -> Dict[str, torch.Tensor]:
        """
        Args:
            gray: [B, 1, H, W] 单通道工业灰度图（任意值域）
        Returns:
            dict:
                logits:   [B, C, H, W] 逐类 logits
                pred:     [B, H, W]    类别索引预测（argmax）
                saliency: [B, 1, He, We] DPG 显著性图（式 4）
                points:   DPG 采样得到的提示点
                iou_pred: [B, C]      掩膜质量预测
                prior:    边缘先验图
        """
        B = gray.shape[0]
        img_size = self.cfg.sam.image_size
        target_size = target_size or (gray.shape[-2], gray.shape[-1])

        # ---- ① 式 (1) 输入自适应 ----
        x, prior = self.input_adapter(gray)

        # ---- ② LoRA 适配编码器：输出图像嵌入 + 多层旁路特征 ----
        feat, side_feats = self.image_encoder(x, return_layers=self.needed_layers)

        # ---- ③ 式 (4)(5) 自动生成缺陷提示 ----
        saliency, dense_prompt, points = self.dpg(side_feats, img_size)

        if not self.cfg.dpg.enabled:
            # 表 6 的 A/B/C 行：DPG 未启用时回退到网格点提示
            points = self.grid_points(B, img_size, device=gray.device)
            dense_prompt = None

        # ---- 提示编码器：稀疏点 → 位置嵌入；稠密掩膜 → 卷积下采样 ----
        sparse_emb, dense_emb = self.prompt_encoder(points=points, masks=dense_prompt)
        dense_pe = self.prompt_encoder.get_dense_pe().to(feat.device).expand(B, -1, -1, -1)

        # ---- ④ 式 (7)(8)(9) 多尺度门控解码 ----
        logits, iou_pred, aux = self.decoder(
            image_embeddings=feat, dense_pe=dense_pe,
            sparse_prompt_embeddings=sparse_emb, dense_prompt=dense_emb,
            side_feats=side_feats, edge_prior=prior, target_size=target_size,
        )

        return {
            "logits": logits,
            "pred": logits.argmax(dim=1),
            "saliency": saliency,
            "points": points,
            "iou_pred": iou_pred,
            "prior": prior,
            "gates": aux["gate_mean"],
        }

    # ------------------------------------------------------------------
    @staticmethod
    def grid_points(B: int, image_size: int, device, n_per_side: int = 4):
        """表 6 基线使用的网格点提示（无 DPG 时的退化方案）。"""
        step = image_size / (n_per_side + 1)
        pts = [( (i + 1) * step, (j + 1) * step )
               for i in range(n_per_side) for j in range(n_per_side)]
        coords = torch.tensor(pts, dtype=torch.float32, device=device)
        coords = coords.unsqueeze(0).expand(B, -1, -1)
        labels = torch.ones((B, coords.shape[1]), dtype=torch.long, device=device)
        return coords, labels

    # ------------------------------------------------------------------
    @torch.no_grad()
    def merge_lora_for_inference(self):
        """训练完成后把 LoRA 增量合并回主干（推理零额外开销，论文 2.3）。"""
        return merge_lora(self)


def build_dp_sam(cfg, num_classes: int = 4) -> DPSAM:
    return DPSAM(cfg, num_classes=num_classes)
