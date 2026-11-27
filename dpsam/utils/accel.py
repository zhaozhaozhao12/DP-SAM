# -*- coding: utf-8 -*-
"""
硬件加速与数据加载统一入口（dpsam/utils/accel.py）
=============================================================================
把「选设备 → 开加速开关 → 建 DataLoader → 观测显存」这条链路收敛到一处，
避免训练/评估/复杂度统计各自重复实现一套，也便于在同一处做性能调优。

针对本项目瓶颈的优化点（均可通过配置关闭，保证 CPU 环境同样可跑）：
-----------------------------------------------------------------------------
1. TF32 矩阵乘
   SAM 的 ViT-B 编码器几乎全部算力集中在 QKV 投影与 FFN 的矩阵乘上。
   Ampere 及之后架构（本项目 RTX 4070 为 sm_89）开启 TF32 后，
   在分割任务上精度损失可忽略，实测可带来约 1.5~3× 的吞吐提升。
2. cuDNN benchmark
   InputAdapter 与 MSG-Decoder 含大量固定形状的卷积，
   开启后 cuDNN 会在首个 batch 自动挑选最优卷积算法。
   注意：输入尺寸必须固定，本项目的 Resize 保证了这一点。
3. channels_last 内存格式
   让卷积走 NHWC 原生实现，进一步减少显存搬运。
4. DataLoader 三件套
   pin_memory（锁页内存，Host→Device 拷贝可异步）
   non_blocking=True（配合上面的异步拷贝，与计算重叠）
   persistent_workers（避免每个 epoch 重新拉起 worker 进程的开销）
5. 冻结主干的前向省图
   SAM 编码器主干被冻结，仅 LoRA 分支需要梯度。
   对「完全冻结且下游不需要其激活梯度」的评估阶段，用 torch.no_grad()
   包裹可省掉整棵反向图的显存与建图开销。
"""

import os
from typing import Optional

import torch
from torch.utils.data import DataLoader


# ----------------------------------------------------------------------------
# 1. 设备
# ----------------------------------------------------------------------------
def select_device(prefer: str = "auto") -> torch.device:
    """
    按偏好选择设备。

    Args:
        prefer: "auto" 优先 CUDA；"cuda" / "cuda:0" / "cpu" 指定设备。
    Returns:
        torch.device
    """
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        print(f"[Accel] 请求 {prefer} 但 CUDA 不可用，回退到 CPU。")
        return torch.device("cpu")
    return torch.device(prefer)


def describe_device(device: torch.device) -> str:
    """返回一行可读的设备描述，写进实验日志便于复现环境对照。"""
    if device.type != "cuda":
        return f"CPU ({os.cpu_count()} 逻辑核心)"
    idx = device.index if device.index is not None else torch.cuda.current_device()
    prop = torch.cuda.get_device_properties(idx)
    return (f"{prop.name} | 显存 {prop.total_memory / 1024 ** 3:.1f} GB | "
            f"CUDA {torch.version.cuda} | PyTorch {torch.__version__}")


# ----------------------------------------------------------------------------
# 2. 加速开关
# ----------------------------------------------------------------------------
def setup_acceleration(device: torch.device, tf32: bool = True,
                       cudnn_benchmark: bool = True, verbose: bool = True) -> dict:
    """
    开启与硬件相关的全局加速开关，并返回实际生效的配置（便于记录到日志）。

    Args:
        device:          目标设备，非 CUDA 时所有开关自动失效。
        tf32:            是否允许 TF32 矩阵乘（Ampere+ 生效）。
        cudnn_benchmark: 是否让 cuDNN 自动挑选卷积算法（输入尺寸必须固定）。
    Returns:
        dict: 实际生效的开关状态。
    """
    applied = {"tf32": False, "cudnn_benchmark": False, "device": str(device)}

    if device.type != "cuda":
        if verbose:
            print(f"[Accel] {describe_device(device)}（GPU 加速开关未启用）")
        return applied

    if tf32 and torch.cuda.get_device_capability(device)[0] >= 8:
        # 这两行分别控制矩阵乘与卷积是否允许降精度到 TF32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        applied["tf32"] = True

    if cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        applied["cudnn_benchmark"] = True

    if verbose:
        print(f"[Accel] {describe_device(device)}")
        print(f"[Accel] TF32={applied['tf32']}  cuDNN.benchmark={applied['cudnn_benchmark']}")
    return applied


def to_channels_last(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """
    在 CUDA 上把模型转为 channels_last 内存格式（NHWC），加速卷积与注意力。

    仅在 CUDA 下启用：CPU 上 NHWC 反而可能变慢。
    """
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


# ----------------------------------------------------------------------------
# 3. 显存观测
# ----------------------------------------------------------------------------
def reset_peak_memory(device: torch.device):
    """清零显存峰值统计，建议在训练开始前调用一次。"""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device: torch.device) -> float:
    """返回自上次 reset 以来的显存峰值（MB）；CPU 返回 0。"""
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 1024 ** 2


def memory_summary(device: torch.device) -> str:
    """返回当前显存占用的一行摘要，便于写进实验报告。"""
    if device.type != "cuda":
        return "N/A (CPU)"
    alloc = torch.cuda.memory_allocated(device) / 1024 ** 2
    peak = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    total = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
    return f"已用 {alloc:.0f} MB / 峰值 {peak:.0f} MB / 总量 {total:.1f} GB"


def empty_cache(device: torch.device):
    """释放 PyTorch 缓存池中未使用的显存（碎片化严重时调用）。"""
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# 4. DataLoader
# ----------------------------------------------------------------------------
def build_loader(dataset, batch_size: int, device: torch.device,
                 shuffle: bool = False, num_workers: Optional[int] = None,
                 drop_last: bool = False, collate_fn=None,
                 pin_memory: Optional[bool] = None) -> DataLoader:
    """
    构造针对当前硬件优化过的 DataLoader。

    关键参数说明：
        pin_memory        锁页内存，使 H→D 拷贝可与计算重叠；仅 CUDA 有意义。
        persistent_workers 复用 worker 进程，省去每轮 fork 的开销；
                          仅在 num_workers > 0 时有效，Windows 下同样适用。
        prefetch_factor   每个 worker 预取的 batch 数，掩盖数据读取延迟。

    Args:
        dataset:      torch.utils.data.Dataset
        batch_size:   批大小
        device:       目标设备（决定 pin_memory 默认值）
        shuffle:      是否打乱
        num_workers:  数据加载进程数；None 时自动取 min(8, CPU 核心数)
        collate_fn:   批处理函数
    """
    if num_workers is None:
        num_workers = min(8, os.cpu_count() or 2)
    # 单进程时 persistent_workers / prefetch_factor 必须关闭，否则 DataLoader 报错
    use_persistent = num_workers > 0
    if pin_memory is None:
        pin_memory = (device.type == "cuda")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=use_persistent,
        prefetch_factor=4 if use_persistent else None,
        drop_last=drop_last,
    )


# ----------------------------------------------------------------------------
# 5. 自动混合精度
# ----------------------------------------------------------------------------
def make_grad_scaler(enabled: bool, device_type: str = "cuda"):
    """兼容新旧 PyTorch 的 GradScaler 构造方式（torch>=2.4 推荐 torch.amp）。"""
    try:
        from torch.amp import GradScaler
        return GradScaler(device_type, enabled=enabled)
    except Exception:                                   # torch < 1.10
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast(enabled: bool, device_type: str = "cuda", dtype=torch.float16):
    """
    兼容新旧 PyTorch 的 autocast。

    Args:
        dtype: CUDA 上默认 fp16；CPU 上 bfloat16 通常更稳定。
    """
    try:
        from torch.amp import autocast as _autocast
        return _autocast(device_type, enabled=enabled, dtype=dtype)
    except Exception:
        return torch.cuda.amp.autocast(enabled=enabled)


def recommended_amp_dtype(device: torch.device) -> torch.dtype:
    """给出推荐的 AMP 数据类型：CPU 用 bf16（数值范围更大，不易溢出）。"""
    return torch.bfloat16 if device.type == "cpu" else torch.float16
