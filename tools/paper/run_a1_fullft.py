# -*- coding: utf-8 -*-
"""
实验 A1：SAM 全参数端到端微调对照（论文 limitation (ii)）
=============================================================================
回答的问题：
    原论文只在**冻结**的 SAM 编码器上注入 LoRA，因此「DP-SAM 落后 DeepLabV3
    6.76 mIoU」这一结论只能约束 **PEFT**，不能约束 **SAM 本身**。本实验把 SAM
    图像编码器
    全部权重解冻做端到端微调，在同一协议下重跑，看差距是被抹平、反转还是保持。

最小改动原则：
    架构、输入、数据划分、增强、损失、优化器、调度、轮次、批大小、AMP、随机种子
    全部沿用 E2_baseline 协议；唯一变化是「编码器适配方式」：
        DP-SAM  → LoRA 低秩增量（编码器权重冻结）
        A1      → 编码器权重直接更新（无 LoRA）

为什么要两个学习率：
    全参数微调对 lr 敏感。若只跑一个 lr，审稿人可以合理质疑「是 lr 没挑好
    而不是 SAM 不行」。因此主干 lr 取 1e-5 与 1e-4 两点（跨一个数量级），
    报告较优者；两点结论一致时，该结论对 lr 稳健。

用法：
    python tools/paper/run_a1_fullft.py               # 跑全部两组（约 3~4 h）
    python tools/paper/run_a1_fullft.py --only lr1e5  # 只跑第一组
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# 与 E2_baseline 完全一致的协议参数
COMMON = [
    "--model", "dpsam",
    "--dataset", "NEU-Seg",
    "--epochs", "12",
    "--batch-size", "8",
    "--image-size", "256",
    "--lr", "5e-4",
    "--seed", "42",
]

# A1 的两个变体：主干 lr = 全局 lr × scale；其余 5.46 M 头部参数恒为 5e-4
VARIANTS = [
    ("lr1e5", "0.02", "outputs/paper/A1_full_ft/sam_full_bb1e-5"),
    ("lr1e4", "0.2",  "outputs/paper/A1_full_ft/sam_full_bb1e-4"),
]


def build_cmd(name, scale, out):
    overrides = (
        f"train.train_encoder=True,"
        f"lora.enabled=False,"
        f"train.train_lora=False,"
        f"train.lr_backbone_scale={scale}"
    )
    return [
        sys.executable,
        os.path.join(HERE, "run_generic.py"),
        *COMMON,
        "--out", out,
        "--overrides", overrides,
    ]


def main():
    ap = argparse.ArgumentParser("A1 全参数微调对照队列")
    ap.add_argument("--only", type=str, default="",
                    choices=["", "lr1e5", "lr1e4"], help="只运行指定变体")
    args = ap.parse_args()

    plan = [v for v in VARIANTS if not args.only or v[0] == args.only]
    print(f"[A1] 计划运行 {len(plan)} 组：{[v[0] for v in plan]}")
    print(f"[A1] 协议：12 epochs / batch 8 / 256×256 / AMP fp16 / seed 42")
    print(f"[A1] 头部 lr 5e-4（与 DP-SAM 完全一致），主干 lr 见下表\n")

    results = []
    for i, (name, scale, out) in enumerate(plan, start=1):
        bb_lr = 5e-4 * float(scale)
        print("=" * 74)
        print(f"[{i}/{len(plan)}] {name}  主干 lr={bb_lr:.0e}  →  {out}")
        print("=" * 74, flush=True)
        t0 = time.time()
        r = subprocess.run(build_cmd(name, scale, out), cwd=ROOT)
        dt = time.time() - t0
        ok = (r.returncode == 0)
        results.append((name, bb_lr, ok, round(dt / 60, 1)))
        print(f"[{name}] 退出码 {r.returncode}，耗时 {dt/60:.1f} 分钟", flush=True)

    print("\n" + "=" * 74)
    print("队列汇总")
    print("=" * 74)
    for name, bb_lr, ok, minutes in results:
        print(f"  {name:<8s} 主干 lr={bb_lr:.0e}  "
              f"{'完成' if ok else '失败':<4s}  用时 {minutes} 分钟")
    print("\n结果见各实验目录下的 result.json")


if __name__ == "__main__":
    main()
