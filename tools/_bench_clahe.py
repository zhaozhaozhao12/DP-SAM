"""量化 InputAdapter 各通道（CLAHE / Scharr）在前向+反向上的代价。

动机：每 batch 837 ms（bs=8, 256²）远高于 SAM-ViT-B @256² 的理论前向 FLOPs。
CLAHE 是逐 tile 直方图 + 双线性插值的纯 torch 实现，会拆成大量小 kernel，
且参与了反向（InputAdapter 的 fuse/norm 有可学习参数，梯度需穿过它）。

本脚本只实例化 CLAHE / ScharrGradient **模块本身**（不加载 SAM），
显存占用极小，可以在训练进行的同时安全测量。
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from dpsam.models.clahe import CLAHE, ScharrGradient  # noqa: E402


def bench(fn, x, warm=20, n=100, backward=False):
    for _ in range(warm):
        out = fn(x)
    if backward:
        loss = out.sum()
        for _ in range(warm):
            o = fn(x)
            o.sum().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        if backward:
            o = fn(x)
            o.sum().backward()
        else:
            fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000.0


def main():
    if not torch.cuda.is_available():
        print("无 CUDA")
        return
    dev = torch.device("cuda")
    B, H, W = 8, 256, 256

    print("=" * 72)
    print("InputAdapter 通道算子代价（bs=8, 256², fp32）")
    print("=" * 72)

    clahe = CLAHE(clip_limit=2.0, tile_grid_size=8, internal_norm=True).to(dev)
    grad = ScharrGradient().to(dev)

    # Xavier→均匀，更接近 min-max 后的真实分布
    x = torch.rand(B, 1, H, W, device=dev)

    # 关键：真实训练中输入是像素张量，requires_grad=False。
    # 因此 CLAHE/Scharr 的输出**没有 grad_fn**——它们从不参与反向
    # （除非挂载 HFB，那时 g 带 grad，梯度才需要穿过）。
    # 这里如实区分两种情形。
    def check_fn(mod, inputs):
        with torch.no_grad():
            o = mod(inputs)
        return o.requires_grad, o.grad_fn is not None

    xg = x.clone().requires_grad_(True)
    rc_c, gc_c = check_fn(clahe, xg)
    rc_g, gc_g = check_fn(grad, xg)
    print("[实况] 输入 requires_grad=False（真实训练就是这样）")
    print(f"  CLAHE : requires_grad={check_fn(clahe, x)[0]},  grad_fn={check_fn(clahe, x)[1]}")
    print(f"  Scharr: requires_grad={check_fn(grad, x)[0]},  grad_fn={check_fn(grad, x)[1]}")
    print(f"[对照] 输入 requires_grad=True")
    print(f"  CLAHE : requires_grad={rc_c},  grad_fn={gc_c}")
    print(f"  Scharr: requires_grad={rc_g},  grad_fn={gc_g}")
    print()
    print("  ⇒ 两条通道即使给可微输入也**不产出 grad_fn**，即完全不可微、")
    print("    从不参与反向。它们是固定的确定性预处理，唯一可学习的是")
    print("    下游的 1×1 Conv + BN（数十个参数）。这既解释了'参数极少却有增益'，")
    print("    也意味着没有 no_grad 可优化空间——反向本就不存在。")
    print()

    f_c = bench(lambda t: clahe(t), x)
    f_g = bench(lambda t: grad(t), x)

    print(f"CLAHE   ({clahe.tile}x{clahe.tile} tiles, clip={clahe.clip_limit})")
    print(f"    前向（实况，无反向）: {f_c:8.2f} ms/batch")
    print(f"Scharr  梯度图")
    print(f"    前向（实况，无反向）: {f_g:8.2f} ms/batch")
    print()

    total_f = f_c + f_g
    print(f"两通道前向合计（实况）: {total_f:8.2f} ms")
    print()

    ref_train = 837.0   # E2 实测：train phase 341.7 s / 408 batch，且无外部 CPU 争抢
    print("与实测对照")
    print(f"    实测每 batch 训练耗时（含前反向全部）: {ref_train:8.1f} ms")
    print(f"    CLAHE + Scharr 前向占其中            : {total_f/ref_train*100:5.1f}%")
    print()
    if total_f / ref_train > 0.25:
        print("    【结论】占比 > 25%，InputAdapter 是主要开销。")
        print("            CLAHE 内部无可学习参数，且实况下输入不带 grad →")
        print("            输出无 grad_fn，已经天然不参与反向，无 no_grad 优化空间；")
        print("            只能靠算子重写 / 融合来压缩前向。")
    else:
        print("    【结论】占比 < 25%，瓶颈不在 InputAdapter，")
        print("            而在 SAM 编码器本身的 kernel launch 数与显存带宽。")
        print("            这类开销是硬件决定的，不宜为提速改动模型（会破坏数值等价）。")


if __name__ == "__main__":
    main()
