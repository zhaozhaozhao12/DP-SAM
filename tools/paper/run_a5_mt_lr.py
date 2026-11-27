# -*- coding: utf-8 -*-
"""
实验 A5：Magnetic-Tile 全参微调的学习率对照（排除混淆变量）
=============================================================================
起因：
    A4 在 Magnetic-Tile 上得到与 NEU-Seg 相反的结果——解冻编码器不但没有
    收益，反而有害：

        DP-SAM  (LoRA) @15 ep  19.30   |   @24 ep  20.50
        SAM-Full       @15 ep  19.69   |   @24 ep  18.13  ← 反而更差

    但 A4 的 SAM-Full 直接沿用了在 **NEU-Seg 上调出来的** 主干 lr = 1e-4
    （lr_backbone_scale=0.2）。MT 训练集只有约 NEU-Seg 的一半（约 1.1k vs 2.2k），
    且 SAM-Full@24 的逐类 IoU 出现多类退化为 0 的塌缩现象——这是典型的
    「全参数微调 lr 过高导致预训练表征被破坏」。

    因此，「解冻在 MT 上有害」这一结论目前还不能被写入论文：必须先排除
    「只是 lr 用错了」这一替代解释。

对照组（全部 24 epochs，关闭早停以保证预算一致）：
    1. samfull_e24_noES     主干 lr 1e-4  (scale 0.2)，关闭早停
                            → 获得严格 24 轮的对应结果
                              （A4 的 samfull_e24 在第 16 轮被早停）
    2. samfull_e24_bb3e-5   主干 lr 3e-5  (scale 0.06)
    3. samfull_e24_bb1e-5   主干 lr 1e-5  (scale 0.02)

    若低 lr 组恢复并超过 DP-SAM 20.50，则 A4 的负面结论是 lr 配置问题；
    若三组均不高于 20.50，则「解冻在 MT 上无益甚至有害」成立，可写入论文。

用法：
    python tools/paper/run_a5_mt_lr.py
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

OUT = "outputs/paper/A5_mt_lr"
DATASET = "Magnetic-Tile"

VARIANTS = [
    ("samfull_e24_noES", 0.2),
    ("samfull_e24_bb3e-5", 0.06),
    ("samfull_e24_bb1e-5", 0.02),
]


def build_cmd(name, scale):
    return [
        sys.executable,
        os.path.join(HERE, "run_generic.py"),
        "--model", "dpsam",
        "--dataset", DATASET,
        "--epochs", "24",
        "--batch-size", "8",
        "--image-size", "256",
        "--lr", "5e-4",
        "--seed", "42",
        "--out", os.path.join(OUT, name),
        "--overrides", ",".join([
            "train.train_encoder=True",
            "lora.enabled=False",
            "train.train_lora=False",
            f"train.lr_backbone_scale={scale}",
            "train.early_stop_patience=999",   # 关闭早停，保证 24 轮预算一致
        ]),
    ]


def main():
    print(f"[A5] Magnetic-Tile 全参微调学习率对照：{len(VARIANTS)} 组 × 24 epochs")
    print("[A5] 关闭早停，其余协议与 E2_baseline / A4 一致")
    print(f"[A5] 输出目录：{OUT}\n")

    results = []
    for i, (name, scale) in enumerate(VARIANTS, start=1):
        print("=" * 74)
        print(f"[{i}/{len(VARIANTS)}] {name}  (主干 lr = 5e-4 × {scale})")
        print("=" * 74, flush=True)
        t0 = time.time()
        r = subprocess.run(build_cmd(name, scale), cwd=ROOT)
        dt = time.time() - t0
        results.append((name, r.returncode == 0, round(dt / 60, 1)))
        print(f"[{name}] 退出码 {r.returncode}，耗时 {dt/60:.1f} 分钟", flush=True)

    print("\n" + "=" * 74)
    print("队列汇总")
    print("=" * 74)
    for name, ok, minutes in results:
        print(f"  {name:<24s} {'完成' if ok else '失败':<4s}  用时 {minutes} 分钟")
    print("\n结果见各实验目录下的 result.json")


if __name__ == "__main__":
    main()
