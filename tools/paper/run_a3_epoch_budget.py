# -*- coding: utf-8 -*-
"""
实验 A3：轮次预算公平性对照（24 epochs）
=============================================================================
起因：
    A1 把 SAM 全参数端到端微调补上后，12 轮下为 79.04（DP-SAM 75.37、
    DeepLabV3-R50 82.13）。但把轮次从 12 延长到 24 之后，SAM-Full 达到
    **82.34**，反超了 12 轮的 DeepLabV3-R50。

    这个"反超"还不能直接用，因为它踩在**预算不对等**上：
    对手只训了 12 轮，SAM-Full 训了 24 轮。要把结论坐实，必须回答两个问题：

      Q1  多给一倍轮次，DP-SAM（LoRA）自己会不会也追上来？
          → 区分「解冻编码器有效」与「单纯训得久」
      Q2  同样多给一倍轮次，DeepLabV3-R50 / LR-ASPP 会不会也涨？
          → 区分「SAM 真的更好」与「只是占了轮次便宜」

对照组（全部 24 epochs，其余协议与 E2_baseline 完全一致）：
    1. dpsam          LoRA + 冻结编码器，延长到 24 轮
    2. deeplabv3_r50  全量训练的强基线，延长到 24 轮
    3. lraspp_mbv3    3.22 M 的轻量级冠军，延长到 24 轮

用法：
    python tools/paper/run_a3_epoch_budget.py
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

OUT = "outputs/paper/A3_epoch_budget"

# 与 E2_baseline 完全一致的协议，仅 epochs 12 → 24
VARIANTS = [
    ("dpsam", "dpsam_e24", {}),
    ("deeplabv3_r50", "deeplabv3_r50_e24", {}),
    ("lraspp_mbv3", "lraspp_mbv3_e24", {}),
]


def build_cmd(model, out):
    return [
        sys.executable,
        os.path.join(HERE, "run_generic.py"),
        "--model", model,
        "--dataset", "NEU-Seg",
        "--epochs", "24",
        "--batch-size", "8",
        "--image-size", "256",
        "--lr", "5e-4",
        "--seed", "42",
        "--out", out,
    ]


def main():
    print("[A3] 轮次预算公平性对照：3 组 × 24 epochs")
    print("[A3] 其余协议与 E2_baseline 完全一致（batch 8 / 256 / lr 5e-4 / seed 42）")
    print(f"[A3] 输出目录：{OUT}\n")

    results = []
    for i, (model, name, _) in enumerate(VARIANTS, start=1):
        out = os.path.join(OUT, name)
        print("=" * 74)
        print(f"[{i}/{len(VARIANTS)}] {model} @24 epochs  →  {out}")
        print("=" * 74, flush=True)
        t0 = time.time()
        r = subprocess.run(build_cmd(model, out), cwd=ROOT)
        dt = time.time() - t0
        results.append((model, r.returncode == 0, round(dt / 60, 1)))
        print(f"[{name}] 退出码 {r.returncode}，耗时 {dt/60:.1f} 分钟", flush=True)

    print("\n" + "=" * 74)
    print("队列汇总")
    print("=" * 74)
    for model, ok, minutes in results:
        print(f"  {model:<18s} {'完成' if ok else '失败':<4s}  用时 {minutes} 分钟")
    print("\n结果见各实验目录下的 result.json")


if __name__ == "__main__":
    main()
