# -*- coding: utf-8 -*-
"""
论文对比实验用基线模型库
=============================================================================
统一规范要求（保证与 DP-SAM 公平对比）：
  · 所有模型包装为 forward(x) -> {"logits": [B,C,H,W], "pred": [B,H,W]}
    以便直接复用 dpsam.engine.evaluator.evaluate 与 DPSAMLoss。
  · 输入为单通道灰度图（NEU-Seg / Magnetic-Tile / GC10-DET 均如此），
    ImageNet 预训练骨干通过「首层卷积权重按通道求和」的方式适配单通道，
    既保留预训练统计量，又不引入额外的输入通道随机初始化。
  · 训练损失统一采用与 DP-SAM 完全相同的组合（Focal + Dice + Tversky +
    Boundary + Label Smoothing），使表 4 比较的是**结构差异**而非损失差异。

模型清单：
    unet                  U-Net（随机初始化，经典基准）
    fcn_r50               FCN-8s / ResNet-50（ImageNet 预训练）
    deeplabv3_r50         DeepLabV3 / ResNet-50（ImageNet 预训练）
    deeplabv3_mbv3        DeepLabV3 / MobileNetV3-Large（轻量）
    lraspp_mbv3           LR-ASPP / MobileNetV3-Large（轻量）
    segformer_b0          SegFormer-B0（随机初始化，Transformer 代表）
    sam_frozen            SAM 冻结编码器 + 原生掩膜解码器 + 网格点提示
                          （论文表 6 方案 A，作为 SAM 路线起点）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
#  统一包装
# --------------------------------------------------------------------------- #
class SegWrapper(nn.Module):
    """把任意「输出 logits」的分割网络包装成 DP-SAM 兼容接口。"""

    def __init__(self, net: nn.Module, num_classes: int, name: str = ""):
        super().__init__()
        self.net = net
        self.num_classes = num_classes
        self.model_name = name

    def _logits(self, x):
        out = self.net(x)
        if isinstance(out, dict):
            return out["out"]
        return out

    def forward(self, x, target_size=None):
        logits = self._logits(x)
        size = target_size if target_size is not None else x.shape[-2:]
        if tuple(logits.shape[-2:]) != tuple(size):
            logits = F.interpolate(logits, size=size, mode="bilinear",
                                   align_corners=False)
        return {"logits": logits, "pred": logits.argmax(dim=1)}


def _adapt_first_conv(net: nn.Module, in_ch: int = 1) -> bool:
    """把骨干首个 Conv2d 的 3 通道权重压缩为单通道（保持预训练有效）。

    返回是否成功找到并替换了首层卷积。
    """
    for name, mod in net.named_modules():
        if isinstance(mod, nn.Conv2d):
            if mod.in_channels == in_ch:
                return True
            if mod.in_channels != 3:
                return False
            new_conv = nn.Conv2d(in_ch, mod.out_channels,
                                 kernel_size=mod.kernel_size,
                                 stride=mod.stride, padding=mod.padding,
                                 bias=(mod.bias is not None))
            with torch.no_grad():
                w = mod.weight.sum(dim=1, keepdim=True)   # 3通道求和，保留响应强度
                new_conv.weight.copy_(w / 3.0)
                if mod.bias is not None:
                    new_conv.bias.copy_(mod.bias)
            # 就地替换
            parent = net
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], new_conv)
            return True
    return False


# --------------------------------------------------------------------------- #
#  U-Net（经典编码器-解码器基准）
# --------------------------------------------------------------------------- #
class _DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4, base=48):
        super().__init__()
        self.enc1 = _DoubleConv(in_channels, base)
        self.enc2 = _DoubleConv(base, base * 2)
        self.enc3 = _DoubleConv(base * 2, base * 4)
        self.enc4 = _DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = _DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = _DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


# --------------------------------------------------------------------------- #
#  SegFormer-B0（手写精简实现，结构与原论文一致）
# --------------------------------------------------------------------------- #
class _DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=True)

    def forward(self, x):
        return self.dw(x)


class _EfficientAttn(nn.Module):
    """带序列缩减（sr_ratio）的高效自注意力，输入输出均为 [B, C, H, W]。"""

    def __init__(self, dim, num_heads, sr_ratio):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Conv2d(dim, dim, 1)
        self.kv_down = (nn.Conv2d(dim, dim, kernel_size=sr_ratio,
                                  stride=sr_ratio)
                        if sr_ratio > 1 else nn.Identity())
        self.k = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).reshape(B, self.num_heads, self.head_dim, H * W)
        q = q.transpose(2, 3)                                  # [B, nh, N, hd]
        kv = self.kv_down(x)
        _, _, h2, w2 = kv.shape
        k = self.k(kv).reshape(B, self.num_heads, self.head_dim, h2 * w2)
        v = self.v(kv).reshape(B, self.num_heads, self.head_dim, h2 * w2)
        k, v = k.transpose(2, 3), v.transpose(2, 3)            # [B, nh, M, hd]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(2, 3).reshape(B, C, H, W)
        return self.proj(out)


class _MixFFN(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.dw = _DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        return self.fc2(self.act(self.dw(self.fc1(x))))


class _SegBlock(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _EfficientAttn(dim, num_heads, sr_ratio)
        self.drop = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = _MixFFN(dim, mlp_ratio)

    def _ln(self, x, norm):
        return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x):
        x = x + self.drop(self.attn(self._ln(x, self.norm1)))
        x = x + self.drop(self.ffn(self._ln(x, self.norm2)))
        return x


class _OverlapPatchEmbed(nn.Module):
    def __init__(self, cin, cout, patch=7, stride=4):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, patch, stride, patch // 2)
        self.norm = nn.LayerNorm(cout)

    def forward(self, x):
        x = self.proj(x)
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SegFormerB0(nn.Module):
    def __init__(self, in_channels=1, num_classes=4,
                 dims=(32, 64, 160, 256), depths=(2, 2, 2, 2),
                 heads=(1, 2, 5, 8), sr_ratios=(8, 4, 2, 1), decoder_dim=256):
        super().__init__()
        stages, c_in = [], in_channels
        for i, d in enumerate(dims):
            stages.append(nn.ModuleList([
                _OverlapPatchEmbed(c_in, d, 7 if i == 0 else 3,
                                   4 if i == 0 else 2),
                nn.ModuleList([_SegBlock(d, heads[i], sr_ratios[i])
                               for _ in range(depths[i])]),
            ]))
            c_in = d
        # 注意：必须用 nn.ModuleList 包一层，否则参数不会被注册进 state_dict
        self.stages = nn.ModuleList(stages)
        self.decode_proj = nn.ModuleList(
            [nn.Conv2d(d, decoder_dim, 1) for d in dims])
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * len(dims), decoder_dim, 1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(decoder_dim, num_classes, 1)

    def forward(self, x):
        feats = []
        for patch, blocks in self.stages:
            x = patch(x)
            for b in blocks:
                x = b(x)
            feats.append(x)
        target = feats[0].shape[-2:]
        outs = [F.interpolate(p(f), size=target, mode="bilinear",
                              align_corners=False)
                for p, f in zip(self.decode_proj, feats)]
        y = self.fuse(torch.cat(outs, dim=1))
        y = F.interpolate(self.head(y), scale_factor=4, mode="bilinear",
                          align_corners=False)
        return y


# --------------------------------------------------------------------------- #
#  工厂函数
# --------------------------------------------------------------------------- #
def list_models():
    return ["unet", "fcn_r50", "deeplabv3_r50", "deeplabv3_mbv3",
            "lraspp_mbv3", "segformer_b0"]


def build_baseline(name: str, num_classes: int = 4, in_channels: int = 1,
                   pretrained: bool = True, verbose: bool = True):
    """构建基线模型。返回的模块已满足 evaluate() / DPSAMLoss 的接口要求。"""
    note = ""
    net = None

    if name == "unet":
        net = UNet(in_channels, num_classes)
        note = "随机初始化"

    elif name in ("fcn_r50", "deeplabv3_r50", "deeplabv3_mbv3", "lraspp_mbv3"):
        try:
            from torchvision.models.segmentation import (
                fcn_resnet50, deeplabv3_resnet50,
                deeplabv3_mobilenet_v3_large, lraspp_mobilenet_v3_large,
            )
            builder, backbone = {
                "fcn_r50": (fcn_resnet50, "r50"),
                "deeplabv3_r50": (deeplabv3_resnet50, "r50"),
                "deeplabv3_mbv3": (deeplabv3_mobilenet_v3_large, "mbv3"),
                "lraspp_mbv3": (lraspp_mobilenet_v3_large, "mbv3"),
            }[name]
        except Exception as e:
            raise RuntimeError(f"torchvision 分割模型不可用：{e}")

        # 统一使用「ImageNet 预训练骨干 + 随机初始化分割头」，
        # 与 DP-SAM「SA-1B 预训练编码器 + 随机初始化轻量模块」在方法上对等；
        # 不采用 COCO 分割权重，以免基线获得额外的分割任务先验。
        weights_backbone = None
        if pretrained:
            try:
                if backbone == "r50":
                    from torchvision.models import ResNet50_Weights
                    weights_backbone = ResNet50_Weights.IMAGENET1K_V1
                else:
                    from torchvision.models import MobileNet_V3_Large_Weights
                    weights_backbone = MobileNet_V3_Large_Weights.IMAGENET1K_V1
            except Exception:
                weights_backbone = None
        # r50 权重在本地缓存可用（resnet50-0676ba61.pth）；mbv3 若无法下载会自动降级
        note = "ImageNet 预训练骨干" if pretrained else "随机初始化"
        try:
            net = builder(weights=None, weights_backbone=weights_backbone,
                          num_classes=num_classes)
        except Exception as e:                      # 权重不可下载时降级
            net = builder(weights=None, weights_backbone=None,
                          num_classes=num_classes)
            note = f"随机初始化（预训练权重不可用：{type(e).__name__}）"
        # 关闭辅助分类头（单输出便于统一接口与节省显存）
        if getattr(net, "aux_classifier", None) is not None:
            net.aux_classifier = None
        if _adapt_first_conv(net, in_channels):
            note += " | 首层卷积已适配 1 通道"

    elif name == "segformer_b0":
        net = SegFormerB0(in_channels, num_classes)
        note = "随机初始化"

    else:
        raise KeyError(f"未知模型 {name}，可选：{list_models()}")

    if verbose:
        n = sum(p.numel() for p in net.parameters())
        print(f"[Model] {name:<16s} 参数 {n/1e6:6.2f} M  ({note})")
    return SegWrapper(net, num_classes, name=name)
