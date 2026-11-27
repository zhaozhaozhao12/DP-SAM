# -*- coding: utf-8 -*-
"""
DP-SAM 默认配置
=============================================================================
所有超参数的取值均对齐论文《面向金属表面缺陷的视觉大模型参数高效微调分割方法》
第 3.2 节"实验设置"，并在注释中标明对应公式编号或表格，便于复现与消融。

目标 85% mIoU 升级（v2）：
    · lr 5e-4 → 1e-3，warmup 2→5，weight_decay 1e-4→5e-4
    · lam_boundary 0.5→2.0，boundary_width 3→5，boundary_weight_max 4→8
    · LoRA target_modules (q,v)→(q,v,k,o)，r_max 16→32，dropout 0→0.1
    · 新增 EMA、Label Smoothing、动态 Focal α、Tversky Loss、高级增强套件
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple, List, Optional


# ----------------------------------------------------------------------------
# 1. SAM 基座（论文 3.2：基座模型选用 SAM 的 ViT-B 版本，编码器约 91 M 参数）
# ----------------------------------------------------------------------------
@dataclass
class SAMCfg:
    variant: str = "vit_b"                 # vit_b / vit_l / vit_h(需自行扩展参数)
    image_size: int = 1024                 # 论文 3.2：输入统一缩放至 1024×1024
    patch_size: int = 16                   # 编码器输出空间尺寸 = 1024/16 = 64
    embed_dim: int = 768                   # ViT-B 隐层维度
    depth: int = 12                        # Transformer 块数 L（式 3 中的 L）
    num_heads: int = 12                    # 多头自注意力头数
    mlp_dim: int = 3072                    # FFN 隐层维度 = 4 × embed_dim
    out_chans: int = 256                   # Neck 输出通道（送入掩膜解码器）
    qkv_bias: bool = True
    use_rel_pos: bool = True               # SAM 的解耦二维相对位置编码
    window_size: int = 14                  # SAM 的窗口注意力尺寸（ViT-B）
    global_attn_indexes: Tuple[int, ...] = (2, 5, 8, 11)
    checkpoint: str = ""


# ----------------------------------------------------------------------------
# 2. 输入自适应层（论文 2.2 / 式 1）
#     X' = BN( Conv_{1x1}( [ I_g ; CLAHE(I_g) ; Grad(I_g) ] ) )
# ----------------------------------------------------------------------------
@dataclass
class InputAdapterCfg:
    enabled: bool = True                   # 表 6 消融 B：仅启用本模块
    use_clahe: bool = True
    clahe_clip: float = 2.0                # CLAHE 限制对比度阈值
    clahe_tile: int = 8                    # 分块尺寸（论文未指定，取常用 8）
    use_grad: bool = True                  # Scharr 梯度幅值图，引入边缘先验
    norm_eps: float = 1e-5
    norm_momentum: float = 0.1
    # 逐样本归一化的锚点（P-2）。默认 "minmax" 保持既有行为与全部历史结果不变。
    # 可选 p1p99 / p5p95 / meanstd / medmad，见 input_adapter.NORM_SCHEMES。
    # 动机：min-max 的锚点正是 saturating clip 作用的同一位置，照度退化会改写
    # 归一化区间本身，实测把非饱和像素的表征扭曲放大 5~9 倍。
    norm_scheme: str = "minmax"


# ----------------------------------------------------------------------------
# 3. LoRA 适配（论文 2.3 / 式 2、式 3）
#     h = W0 x + (α/r)·B·A·x          r_l = max(r_min, round(r_max·(1-(l-1)/(L-1))^γ))
# ----------------------------------------------------------------------------
@dataclass
class LoRACfg:
    enabled: bool = True                   # 表 6 消融 C
    target_modules: Tuple[str, ...] = ("q", "v", "k", "o")  # 85%目标：全头
    r_max: int = 32                        # 16→32，更大秩提升模型容量
    r_min: int = 16                        # 4→16，保持足够表达力
    gamma: float = 1.0                     # 论文 3.2：衰减指数 γ = 1.0
    alpha_scale: float = 2.0               # 论文 3.2：α = 2r，即 α/r = 2
    dropout: float = 0.1                   # 0.0→0.1，防过拟合小数据集
    depth_decay: bool = False              # True→False，初期全深度 fine-tune
    merge_after_train: bool = False        # 训练后是否把 (α/r)BA 合并回 W0（推理零开销）
    adapter_scale: float = 0.1             # 新增：small initialization 防止扰动 encoder


# ----------------------------------------------------------------------------
# 4. 缺陷提示自动生成模块 DPG（论文 2.4 / 式 4、5、6）
# ----------------------------------------------------------------------------
@dataclass
class DPGCfg:
    enabled: bool = True                   # 表 6 消融 D
    agg_layers: Optional[Tuple[int, ...]] = None   # None → 自动按 L 计算 (3,6,9,12)
    head_channels: int = 128               # 1×1 卷积统一通道数
    hidden_channels: int = 64              # 显著性头中间通道
    lam: float = 1.0                       # 论文 3.2：λ = 1.0
    num_pos_points: int = 5                # 论文 3.2：N_p = 5
    num_neg_points: int = 3                # 论文 3.2：N_n = 3
    suppress_radius: float = 4.0           # 论文 3.2：抑制半径 ρ = 4
    use_dense_prompt: bool = True          # 稠密掩膜提示
    use_sparse_prompt: bool = True         # 稀疏点提示
    dense_thresh: float = 0.5              # 稠密提示二值化阈值（送入提示编码器前）


# ----------------------------------------------------------------------------
# 5. 多尺度门控轻量解码器 MSG-Decoder（论文 2.5 / 式 7、8、9）
# ----------------------------------------------------------------------------
@dataclass
class DecoderCfg:
    enabled: bool = True                   # 表 6 消融 E（False → 回退到 SAM 原生解码路径）
    fuse_layers: Tuple[int, ...] = (4, 8, 12)
    fuse_channels: int = 256
    transformer_depth: int = 2             # SAM 双向注意力层数
    transformer_mlp_dim: int = 2048
    transformer_num_heads: int = 8
    upsample_stages: Optional[int] = None  # None → 自动推到 image_size // 2
    use_edge_prior: bool = True            # 与输入自适应层的边缘先验图拼接
    depthwise: bool = True                 # 深度可分离卷积（式 14 的轻量化依据）
    num_mask_tokens: Optional[int] = None  # None → 等于类别数 C（每类一个动态核）


# ----------------------------------------------------------------------------
# 6. 边界感知复合损失（论文 2.6 / 式 10~13）+ 85% mIoU 升级
#     L = λ1·L_Focal + λ2·L_Dice + λ3·L_Bnd + λ4·L_DPG
# ----------------------------------------------------------------------------
@dataclass
class LossCfg:
    lam_focal: float = 1.0                 # λ1
    lam_dice: float = 1.0                  # λ2
    lam_boundary: float = 2.0              # λ3（原 0.5，大幅上调以修复 BIoU 仅 6.98 的问题）
    lam_dpg: float = 1.0                   # λ4（原 0.5，强化 DPG 辅助监督）
    focal_alpha: float = 0.25              # a_t
    focal_beta: float = 2.0                # β
    boundary_width: int = 5                # d（原 3，扩大边界带宽度）
    boundary_weight_max: float = 8.0       # w_n 上界（原 4.0）
    dice_eps: float = 0.1                  # ε（原 1.0，降低以提升对小目标的敏感度）
    use_boundary: bool = True              # 表 6 消融 F
    multiclass_mode: str = "one_vs_rest"
    label_smoothing: float = 0.05          # 新增：标签平滑，防止过度自信
    dynamic_focal_alpha: bool = False      # 新增：按类频率倒数加权
    use_tversky: bool = False              # 新增：Tversky Loss
    tversky_alpha: float = 0.3             # 对假阳性更敏感
    tversky_beta: float = 0.7              # 对假阴性更宽容
    lam_tversky: float = 0.3               # Tversky 项权重（原硬编码 0.3）
    # SoftIoU（X1，方案批次一）：默认 0 = 关闭，保持与既有实验逐位一致
    lam_softiou: float = 0.0
    softiou_eps: float = 1e-6              # 仅作除零保护，与 dice_eps 语义不同


# ----------------------------------------------------------------------------
# 7. 数据（论文 3.1）与训练（论文 3.2 + 85% mIoU 升级）
# ----------------------------------------------------------------------------
@dataclass
class DataCfg:
    dataset: str = "NEU-Seg"               # NEU-Seg / Magnetic-Tile / GC10-DET
    root: str = ""
    num_classes: int = 4                   # 含背景：背景 + 夹杂 + 补丁 + 划痕
    ignore_index: int = 255
    in_channels: int = 1                   # 工业灰度图
    train_split: str = "train.txt"
    val_split: str = "val.txt"
    test_split: str = "test.txt"
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)   # 8:1:1
    seed: int = 42
    num_workers: int = 4
    fewshot_ratio: float = 1.0             # 3.6 小样本实验：1/5/10/25/50/100 %
    binary_defects: bool = False           # B 队列：所有缺陷类合并为 1 类（跨域标签空间不兼容）
    subsample_seed: int = 42               # B 队列：子集抽样专用种子（与 train.seed 解耦）
    # 基础增强（论文 3.2）：翻转 + 旋转 ±30° + 亮度对比度 ±30% + 高斯噪声
    hflip: float = 0.5
    vflip: float = 0.5
    rot_degree: float = 30.0               # 15→30
    brightness: float = 0.3                # 0.2→0.3
    contrast: float = 0.3                  # 0.2→0.3
    gauss_noise_std: float = 0.02
    gauss_noise_prob: float = 0.5
    # 高级增强参数（aug_level="advanced" 时启用）
    aug_level: str = "basic"               # basic / advanced
    color_jitter: float = 0.3              # HSV 抖动强度
    blur_sigma: float = 1.5                # Gaussian Blur 标准差
    cutout_n_holes: int = 3                # CutOut 空洞数
    cutout_length: float = 0.2             # CutOut 边长比例
    erode_dilate_prob: float = 0.3         # 随机腐蚀/膨胀概率
    defect_insert_prob: float = 0.3        # 缺陷合成粘贴概率
    defect_source_class: int = 1           # copy-paste 定向源类（1=夹杂）


@dataclass
class TrainCfg:
    epochs: int = 50                       # 论文 100 轮；8GB 显存下 50 轮已收敛
    batch_size: int = 8
    lr: float = 1e-3                       # 5e-4→1e-3，加速收敛
    weight_decay: float = 5e-4             # 1e-4→5e-4，更强正则化
    scheduler: str = "cosine"
    warmup_epochs: int = 5                 # 2→5，更长预热稳定 LoRA 初值
    min_lr: float = 1e-7                   # 1e-6→1e-7，更彻底退火
    early_stop_patience: int = 10          # 20→10，及时停止
    accum_steps: int = 2                   # 1→2，等效 batch_size=16
    train_input_adapter: bool = True
    # 高频支路：P-3 的探路实验只解冻它，其余全部冻结，
    # 以保证「继续训练」本身的效果能被安慰剂臂分离出来。
    train_hfb: bool = True
    train_lora: bool = True
    train_dpg: bool = True
    train_prompt_encoder: bool = True
    train_decoder: bool = True
    # ---- 全参数端到端微调对照（论文 limitation (ii) / 实验 A1）----
    # train_encoder=True 时解冻 SAM 图像编码器全部权重，做端到端微调；
    # 与 LoRA 方案构成最小改动对照：架构、损失、数据、轮次完全一致，
    # 唯一差异是「编码器适配方式」= 低秩增量 vs 全权重更新。
    # 默认 False，保证原有 PEFT 实验行为不变。
    train_encoder: bool = False
    # 主干相对全局 lr 的倍率（分组学习率）。1.0 = 与头部同 lr；
    # 全参数微调常用 0.1~1.0，取值更小时对预训练表征更保守。
    lr_backbone_scale: float = 1.0
    # 显存不足时可对 Transformer block 启用梯度检查点（时间换空间）
    grad_checkpoint: bool = False
    amp: bool = True                       # 自动混合精度（CUDA 环境用 fp16）
    grad_clip: float = 1.0                 # 梯度裁剪，防首 epoch cudnn benchmark 期间梯度爆炸
    log_interval: int = 20
    val_interval: int = 2                  # 1→2，每2轮评估一次节省时间
    save_dir: str = "outputs"
    device: str = "auto"                   # auto / cuda / cpu
    seed: int = 42
    use_ema: bool = True                   # 新增：EMA
    ema_decay: float = 0.999               # 标准值
    ema_start_epoch: int = 3               # 等基础收敛后再启用 EMA
    aug_level: str = "basic"               # basic / advanced（与 data.aug_level 保持一致）


# ----------------------------------------------------------------------------
# 8. 评价（论文 3.3）
# ----------------------------------------------------------------------------
@dataclass
class HFBCfg:
    """可学习高频支路（阶段 3 · P-3）。

    判据：训练后的增益必须显著超过固定 unsharp 的 +1.67 mIoU，
    否则该模块不成立（应如实写成负面结果）。
    """
    enabled: bool = False                  # 默认关闭，保证既有实验行为不变
    sigmas: Tuple[float, ...] = (0.8, 1.2, 2.4)   # 中间值与固定 unsharp 的 σ=1.2 对齐
    gamma_init: float = 0.0                # 0=恒等（等价原模型）；1≈等价固定 unsharp
    mode: str = "scalar"                   # scalar / spatial
    learn_mix: bool = True


@dataclass
class EvalCfg:
    boundary_width: int = 2                # BIoU 的边界带宽度
    hd_percentile: float = 95.0            # HD95
    include_background: bool = True        # 论文 3.3：统一采用含背景计算
    save_vis: bool = False
    vis_dir: str = "outputs/vis"
    batch_size: int = 8                    # 评估批大小
    max_detail_samples: int = 200          # BIoU/HD95 最多计算的样本数


@dataclass
class Config:
    sam: SAMCfg = field(default_factory=SAMCfg)
    input_adapter: InputAdapterCfg = field(default_factory=InputAdapterCfg)
    hfb: HFBCfg = field(default_factory=HFBCfg)
    lora: LoRACfg = field(default_factory=LoRACfg)
    dpg: DPGCfg = field(default_factory=DPGCfg)
    decoder: DecoderCfg = field(default_factory=DecoderCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    data: DataCfg = field(default_factory=DataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def to_dict(self):
        return asdict(self)


def build_config(**overrides) -> Config:
    """从关键字覆盖项构造配置，支持 'lora.r_max=8' 这类点号路径。"""
    cfg = Config()
    for k, v in overrides.items():
        if v is None:
            continue
        parts = k.split(".")
        if len(parts) == 1:
            assert hasattr(cfg, parts[0]), f"未知配置项: {k}"
            setattr(cfg, parts[0], v)
        else:
            obj = getattr(cfg, parts[0])
            for p in parts[1:-1]:
                obj = getattr(obj, p)
            assert hasattr(obj, parts[-1]), f"未知配置项: {k}"
            setattr(obj, parts[-1], v)
    return cfg


# ----------------------------------------------------------------------------
# 表 6 / 表 7 的消融预设：直接返回对应行的配置差异
# ----------------------------------------------------------------------------
def lite_variant() -> dict:
    """轻量预设：把可训练参数压到论文 2.7 宣称的"约 1.9%"量级。"""
    return {
        "decoder.transformer_depth": 1,
        "decoder.transformer_mlp_dim": 512,
        "decoder.fuse_channels": 128,
        "dpg.head_channels": 64,
        "dpg.hidden_channels": 32,
    }


def ablation_variant(name: str) -> dict:
    """返回论文表 6、表 7 各消融方案的超参覆盖字典。"""
    table6 = {
        "A": dict(**{"input_adapter.enabled": False, "lora.enabled": False,
                     "dpg.enabled": False, "decoder.enabled": False,
                     "loss.use_boundary": False}),
        "B": dict(**{"input_adapter.enabled": True, "lora.enabled": False,
                     "dpg.enabled": False, "decoder.enabled": False, "loss.use_boundary": False}),
        "C": dict(**{"input_adapter.enabled": True, "lora.enabled": True,
                     "dpg.enabled": False, "decoder.enabled": False, "loss.use_boundary": False}),
        "D": dict(**{"input_adapter.enabled": True, "lora.enabled": True,
                     "dpg.enabled": True, "decoder.enabled": False, "loss.use_boundary": False}),
        "E": dict(**{"input_adapter.enabled": True, "lora.enabled": True,
                     "dpg.enabled": True, "decoder.enabled": True, "loss.use_boundary": False}),
        "F": dict(**{"input_adapter.enabled": True, "lora.enabled": True,
                     "dpg.enabled": True, "decoder.enabled": True, "loss.use_boundary": True}),
        # G：完整流水线但**不含** DPG——用于回答"去掉 DPG 会不会更好"的反事实对照。
        #    与 F 唯一差异是 dpg.enabled，其余（含 MSG-Decoder 与边界损失）完全一致。
        "G": dict(**{"input_adapter.enabled": True, "lora.enabled": True,
                     "dpg.enabled": False, "decoder.enabled": True,
                     "loss.use_boundary": True}),
    }
    table7 = {
        "L1": dict(**{"lora.target_modules": ("q",), "lora.depth_decay": False}),
        "L2": dict(**{"lora.target_modules": ("v",), "lora.depth_decay": False}),
        "L3": dict(**{"lora.target_modules": ("q", "v"), "lora.depth_decay": False}),
        "L4": dict(**{"lora.target_modules": ("q", "k", "v", "o"), "lora.depth_decay": False}),
        "L5": dict(**{"lora.target_modules": ("q", "v"), "lora.depth_decay": False,
                      "lora.r_max": 8, "lora.r_min": 8}),
        "L6": dict(**{"lora.target_modules": ("q", "v"), "lora.depth_decay": True,
                      "lora.r_max": 16, "lora.r_min": 4}),
        # 新增：目标 85% mIoU 推荐配置（高秩+全头+dropout）
        "L7": dict(**{"lora.target_modules": ("q", "v", "k", "o"), "lora.depth_decay": False,
                       "lora.r_max": 32, "lora.r_min": 16, "lora.dropout": 0.1,
                       "lora.adapter_scale": 0.1}),
    }
    pool = {**table6, **table7}
    assert name in pool, f"未知消融方案 {name}，可选：{sorted(pool)}"
    return pool[name]
