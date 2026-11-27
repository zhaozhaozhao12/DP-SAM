# -*- coding: utf-8 -*-
"""通用工具：随机种子、设备选择、参数量统计、计时。

其中 count_parameters / count_trainable_parameters 直接服务于论文表 8
（总参数量、可训练参数量、占比）的统计。
"""

import os
import random
import time
from contextlib import contextmanager

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False):
    """固定所有随机源，保证 3.1 节“所有对比方法采用相同划分”可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(prefer: str = "auto") -> torch.device:
    """设备选择。实现统一放在 dpsam/utils/accel.py，此处保留旧入口以兼容既有调用。"""
    from .accel import select_device as _select_device
    return _select_device(prefer)


def count_parameters(model: torch.nn.Module):
    """返回 (总参数量, 可训练参数量, 可训练占比 %)，对应论文表 8。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = 100.0 * trainable / total if total else 0.0
    return total, trainable, ratio


def format_params(n: int) -> str:
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.2f} K"


def count_flops(model: torch.nn.Module, input_shape=(1, 1, 1024, 1024), device="cpu"):
    """粗略统计 FLOPs（MacOps × 2）。

    优先使用 thop；未安装时退化为“统计卷积/矩阵乘的乘加次数”的近似实现，
    结果仅供参考，论文表 8 建议使用 thop 在同一输入尺寸(1024×1024)下统一测定。
    """
    try:
        from thop import profile  # type: ignore
        x = torch.randn(*input_shape, device=device)
        macs, _ = profile(model, inputs=(x,), verbose=False)
        return 2.0 * macs
    except Exception:
        return _approx_flops(model, input_shape, device)


def _approx_flops(model, input_shape, device):
    """基于 forward hook 的乘加运算近似统计（不覆盖全部算子，仅量级参考）。"""
    total = {"macs": 0.0}
    hooks = []

    def _hook(module, inp, out):
        if isinstance(module, torch.nn.Conv2d):
            if not inp or inp[0] is None:
                return
            x = inp[0]
            kh, kw = module.kernel_size
            cout, cin = module.weight.shape[0], module.weight.shape[1]
            groups = module.groups
            oh, ow = out.shape[-2], out.shape[-1]
            macs = oh * ow * cout * (cin // groups) * kh * kw
            if module.bias is not None:
                macs += oh * ow * cout
            total["macs"] += macs
        elif isinstance(module, torch.nn.Linear):
            if not inp or inp[0] is None:
                return
            macs = inp[0].numel() // max(inp[0].shape[-1], 1) * module.weight.shape[0] \
                * module.weight.shape[1]
            total["macs"] += macs

    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            hooks.append(m.register_forward_hook(_hook))

    model.eval()
    with torch.no_grad():
        model(torch.randn(*input_shape, device=device))
    for h in hooks:
        h.remove()
    return 2.0 * total["macs"]


@contextmanager
def timer(name: str = "", verbose: bool = True):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if verbose:
        print(f"[Timer] {name}: {dt * 1000:.2f} ms")


def measure_fps(model, input_shape=(1, 1, 1024, 1024), device="cpu",
                warmup=5, repeat=20):
    """测量推理帧率（论文表 8 的 FPS 指标）。"""
    model.eval()
    x = torch.randn(*input_shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeat):
            model(x)
        if device != "cpu":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / repeat
    return 1.0 / max(dt, 1e-9)


def make_grad_scaler(enabled: bool, device_type: str = "cuda"):
    """兼容新旧 PyTorch 的 GradScaler。实现见 dpsam/utils/accel.py。"""
    from .accel import make_grad_scaler as _make_grad_scaler
    return _make_grad_scaler(enabled, device_type)


def autocast(enabled: bool, device_type: str = "cuda"):
    """兼容新旧 PyTorch 的 autocast。实现见 dpsam/utils/accel.py。"""
    from .accel import autocast as _autocast
    return _autocast(enabled, device_type)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


class AverageMeter:
    """训练日志用的滑动平均。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __repr__(self):
        return f"{self.avg:.4f}"
