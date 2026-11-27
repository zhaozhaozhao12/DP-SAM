# -*- coding: utf-8 -*-
"""
实验 A4：跨数据集轮次预算对照（Magnetic-Tile）
=============================================================================
起因：
    A3 已证明 NEU-Seg 上「DP-SAM 落后 6.76 mIoU」这一头条结论中，
    82% 是训练预算不对等 + 主干冻结造成的协议伪影，真实残余仅 -1.20。

    但 A3 只在 NEU-Seg 一个数据集上成立。要让「现有基准系统性低估 SAM」
    从单一数据集的观察升级为**可推广的评测协议结论**，必须在第二个数据集
    上验证同样的预算敏感性是否复现。

    选 Magnetic-Tile 的原因：E3 中 DP-SAM 19.30 vs DeepLabV3-R50 27.64，
    差距 -8.34（比 NEU-Seg 的 -6.76 更大），且 15 轮仅 45 分钟，成本可控。
    （GC10-DET 12 轮就要 209 分钟，留作后续。）

设计：
    在 Magnetic-Tile 上补齐 24 轮的全模型网格，并对 SAM-Full 额外补 15 轮，
    以便计算 SAM-Full 自身的预算敏感性：

      模型                15 轮          24 轮
      DP-SAM (LoRA)       已有 19.30     本次补
      SAM-Full            本次补         本次补
      DeepLabV3-R50       已有 27.64     本次补
      LR-ASPP-MBV3        本次补         本次补

    除轮次/数据集外，协议与 E2_baseline 一致（batch 8 / 256 / lr 5e-4 / seed 42）。

用法：
    python tools/paper/run_a4_mt_budget.py
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

OUT = "outputs/paper/A4_mt_budget"
DATASET = "Magnetic-Tile"

# (模型, 输出名, epochs, 额外 overrides)
VARIANTS = [
    ("dpsam",         "dpsam_e24",         24, {}),
    ("deeplabv3_r50", "deeplabv3_r50_e24", 24, {}),
    ("lraspp_mbv3",   "lraspp_mbv3_e24",   24, {}),
    ("dpsam",         "samfull_e24",       24, {
        "train.train_encoder": "True",
        "lora.enabled": "False",
        "train.train_lora": "False",
        "train.lr_backbone_scale": "0.2",   # 5e-4 * 0.2 = 1e-4，与 A1 最优组一致
    }),
    ("dpsam",         "samfull_e15",       15, {
        "train.train_encoder": "True",
        "lora.enabled": "False",
        "train.train_lora": "False",
        "train.lr_backbone_scale": "0.2",
    }),
    ("lraspp_mbv3",   "lraspp_mbv3_e15",   15, {}),
]


def build_cmd(model, out, epochs, overrides):
    cmd = [
        sys.executable,
        os.path.join(HERE, "run_generic.py"),
        "--model", model,
        "--dataset", DATASET,
        "--epochs", str(epochs),
        "--batch-size", "8",
        "--image-size", "256",
        "--lr", "5e-4",
        "--seed", "42",
        "--out", out,
    ]
    if overrides:
        cmd += ["--overrides", ",".join(f"{k}={v}" for k, v in overrides.items())]
    return cmd


def main():
    print(f"[A4] 跨数据集轮次预算对照：{DATASET}，{len(VARIANTS)} 组")
    print("[A4] 其余协议与 E2_baseline 一致（batch 8 / 256 / lr 5e-4 / seed 42）")
    print(f"[A4] 输出目录：{OUT}\n")

    results = []
    for i, (model, name, epochs, ov) in enumerate(VARIANTS, start=1):
        out = os.path.join(OUT, name)
        print("=" * 74)
        print(f"[{i}/{len(VARIANTS)}] {model} @{epochs} epochs  →  {out}")
        if ov:
            print(f"      overrides: {ov}")
        print("=" * 74, flush=True)
        t0 = time.time()
        r = subprocess.run(build_cmd(model, out, epochs, ov), cwd=ROOT)
        dt = time.time() - t0
        results.append((name, r.returncode == 0, round(dt / 60, 1)))
        print(f"[{name}] 退出码 {r.returncode}，耗时 {dt/60:.1f} 分钟", flush=True)

    print("\n" + "=" * 74)
    print("队列汇总")
    print("=" * 74)
    for name, ok, minutes in results:
        print(f"  {name:<20s} {'完成' if ok else '失败':<4s}  用时 {minutes} 分钟")
    print("\n结果见各实验目录下的 result.json")


if __name__ == "__main__":
    main()
