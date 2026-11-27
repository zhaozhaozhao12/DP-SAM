# -*- coding: utf-8 -*-
"""
二值形态学与距离变换工具（服务于式 12 的边界带与式 19 的 HD95）
=============================================================================
式 (12)：  B = { n | dist(n, ∂M_gt) ≤ d }
式 (19)：  HD95 = max{ P95( min_{b∈∂B} ||a-b||, a∈∂A ), P95( min_{a∈∂A} ||b-a||, b∈∂B ) }

优先使用 scipy.ndimage.distance_transform_edt（精确欧氏距离、速度快）；
scipy 不可用时退化为纯 torch 的倒角距离变换（chamfer，3×3 邻域两遍扫描），
精度略低但无需额外依赖。
"""

import torch

try:
    import numpy as np
    from scipy import ndimage as _ndi
    _HAS_SCIPY = True
except Exception:      # pragma: no cover
    _HAS_SCIPY = False


_INF = 1e8


def _edt_scipy(mask: torch.Tensor) -> torch.Tensor:
    """mask: bool [B,H,W]，返回到最近 True 像素的欧氏距离 [B,H,W]。"""
    out = np.empty(mask.shape, dtype=np.float32)
    m = mask.detach().cpu().numpy().astype(bool)
    for b in range(m.shape[0]):
        out[b] = _ndi.distance_transform_edt(~m[b]).astype(np.float32)
    return torch.from_numpy(out).to(mask.device)


def _scan_horizontal(row: torch.Tensor) -> torch.Tensor:
    """行内扫描：dist[x] = min_k ( init[k] + |x-k| )，用累积最小实现 O(1) 循环。"""
    # 左→右
    W = row.shape[1]
    idx = torch.arange(W, device=row.device, dtype=row.dtype)
    left = torch.cummin(row - idx, dim=1).values + idx
    # 右→左
    ridx = idx.flip(0)
    right = torch.cummin((row + idx).flip(1), dim=1).values.flip(1) - idx
    return torch.minimum(left, right)


def _edt_chamfer(mask: torch.Tensor) -> torch.Tensor:
    """纯 torch 的倒角距离变换：正向 + 反向两遍扫描，近似欧氏距离。"""
    B, H, W = mask.shape
    f = torch.where(mask, torch.zeros((), device=mask.device, dtype=torch.float32),
                    torch.full((), _INF, device=mask.device, dtype=torch.float32))
    f = f.expand(B, H, W).contiguous()
    for y in range(H):
        if y > 0:
            prev = f[:, y - 1]
            cur = f[:, y]
            cur = torch.minimum(cur, prev + 1.0)
            cur = torch.minimum(cur, torch.cat([prev[:, 1:] + 1.0,
                                                prev[:, :1] + _INF], dim=1))
            cur = torch.minimum(cur, torch.cat([prev[:, :1] + _INF,
                                                prev[:, :-1] + 1.0], dim=1))
            f[:, y] = cur
        f[:, y] = _scan_horizontal(f[:, y])
    for y in range(H - 1, -1, -1):
        if y < H - 1:
            nxt = f[:, y + 1]
            cur = f[:, y]
            cur = torch.minimum(cur, nxt + 1.0)
            cur = torch.minimum(cur, torch.cat([nxt[:, 1:] + 1.0,
                                                nxt[:, :1] + _INF], dim=1))
            cur = torch.minimum(cur, torch.cat([nxt[:, :1] + _INF,
                                                nxt[:, :-1] + 1.0], dim=1))
            f[:, y] = cur
        f[:, y] = _scan_horizontal(f[:, y])
    return f


def distance_to(mask: torch.Tensor) -> torch.Tensor:
    """到最近 True 像素的距离场。[B,H,W] bool → [B,H,W] float"""
    if _HAS_SCIPY and mask.is_cpu:
        return _edt_scipy(mask)
    return _edt_chamfer(mask)


def boundary_of(mask: torch.Tensor) -> torch.Tensor:
    """取二值掩膜的轮廓：mask 且 四邻域存在非 mask。

    ∂M = M \\ (M ⊖ B)，即用四邻域最小值池化实现一次腐蚀。
    """
    if mask.dim() == 4:                    # [B,1,H,W] → [B,H,W]
        mask = mask[:, 0]
    m = mask.float()
    eroded = -torch.nn.functional.max_pool2d(-m.unsqueeze(1), kernel_size=3,
                                             stride=1, padding=1).squeeze(1)
    return (m > 0.5) & (eroded < 0.5)


def boundary_band(mask: torch.Tensor, width: int) -> torch.Tensor:
    """式 (12) 的边界带 B = { n | dist(n, ∂M_gt) ≤ d }"""
    bnd = boundary_of(mask)
    dist = distance_to(bnd)
    return bnd, dist


def one_hot(gt: torch.Tensor, num_classes: int, ignore_index: int = 255):
    """[B,H,W] 类别索引 → [B,C,H,W] 0/1 + 有效像素掩码。"""
    valid = (gt != ignore_index)
    g = gt.clone()
    g[~valid] = 0
    oh = torch.nn.functional.one_hot(g.long(), num_classes).permute(0, 3, 1, 2).float()
    return oh, valid.unsqueeze(1)
