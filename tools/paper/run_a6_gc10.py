# -*- coding: utf-8 -*-
"""
实验 A6：GC10-DET 第三数据集判别（两区制假设的检验）
=============================================================================
起因：
    A4 发现「解冻编码器是否有益」呈数据集依赖的两区制：

        NEU-Seg       train 3267 / 4 类 / **每类 1089 张**  → 解冻 +3.19
        Magnetic-Tile train 1073 / 6 类 / **每类  215 张**  → 解冻 −2.37

    E3 中 GC10-DET 的差距（DP-SAM 18.59 vs DeepLabV3 31.51，−12.92）是三个
    数据集里**最大的**，但它的规模位置很微妙：

        GC10-DET      train 1840 / 11 类 / **每类  184 张**

    即：按**训练总规模**它落在 NEU-Seg 与 MT 之间（更靠近 MT）；
    但按**每类平均样本数**它是三者中最低的（甚至低于 MT）。

    无论哪种判据都预测 GC10 属于「小数据区制」（解冻无益甚至有害）。
    因此 GC10 的作用是把这两个候选判据分开来检验：

      · 若 GC10 表现为解冻无益 → 两种判据都成立，区制结论可外推
      · 若 GC10 表现为解冻有益 → **两种判据都被推翻**，说明决定因素不是规模
        （更可能是源域与自然图像的相似度），论文需重新归因

对照组设计（沿用 E3 的 12 轮预算，保证与已有结果可比）：

    已有（E3，无需重跑）：
        gc10_dpsam           18.59
        gc10_deeplabv3_r50   31.51

    本次补齐：
        1. samfull_e12        编码器全微调，主干 lr 1e-4（与 NEU/MT 同协议）
                              ≈ 4.5 h
        2. lraspp_mbv3_e12    轻量级 CNN 参考，补齐「容量 vs 性能」表
                              ≈ 2.7 h

    GC10 单轮很贵（DP-SAM 16.8 min/epoch，约为 MT 的 5.7 倍），
    因此不排 24 轮网格；12 轮已可完成预算匹配的同条件判别。

用法：
    python tools/paper/run_a6_gc10.py            # 等待 A5 结束后开始
    python tools/paper/run_a6_gc10.py --no-wait  # 立即开始
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

OUT = "outputs/paper/A6_gc10"
DATASET = "GC10-DET"

# 等待 A5 全部三组落盘后再启动，避免两块试验抢占 8 GB 显存
WAIT_FOR = [
    "outputs/paper/A5_mt_lr/samfull_e24_noES/result.json",
    "outputs/paper/A5_mt_lr/samfull_e24_bb3e-5/result.json",
    "outputs/paper/A5_mt_lr/samfull_e24_bb1e-5/result.json",
]

VARIANTS = [
    ("samfull_e12", "dpsam", [
        "train.train_encoder=True",
        "lora.enabled=False",
        "train.train_lora=False",
        "train.lr_backbone_scale=0.2",
        "train.early_stop_patience=999",
    ]),
    ("lraspp_mbv3_e12", "lraspp_mbv3", [
        "train.early_stop_patience=999",
    ]),
]


def wait_for_a5(timeout_min=180):
    t0 = time.time()
    while True:
        missing = [p for p in WAIT_FOR if not os.path.isfile(os.path.join(ROOT, p))]
        if not missing:
            print("[A6] A5 三组结果已就位，开始 GC10-DET 队列\n", flush=True)
            return True
        el = (time.time() - t0) / 60
        if el > timeout_min:
            print(f"[A6] 等待超时（{timeout_min} 分钟），仍有结果缺失：{missing}", flush=True)
            return False
        print(f"[A6] 等待 A5 结束 … 已完成 {len(WAIT_FOR)-len(missing)}/{len(WAIT_FOR)}"
              f"（已等 {el:.0f} 分钟）", flush=True)
        time.sleep(60)


def build_cmd(name, model, overrides):
    cmd = [
        sys.executable,
        os.path.join(HERE, "run_generic.py"),
        "--model", model,
        "--dataset", DATASET,
        "--epochs", "12",
        "--batch-size", "8",
        "--image-size", "256",
        "--lr", "5e-4",
        "--seed", "42",
        "--out", os.path.join(OUT, name),
        "--overrides", ",".join(overrides),
    ]
    return cmd


def main():
    no_wait = "--no-wait" in sys.argv
    print(f"[A6] GC10-DET 第三数据集判别：{len(VARIANTS)} 组 × 12 epochs")
    print("[A6] GC10 规模：train 1840 / val 225 / test 241 / 11 类")
    print(f"[A6] 输出目录：{OUT}\n")

    if not no_wait:
        if not wait_for_a5():
            print("[A6] 未等到 A5，退出。")
            return

    results = []
    for i, (name, model, ov) in enumerate(VARIANTS, start=1):
        print("=" * 74)
        print(f"[{i}/{len(VARIANTS)}] {name}  (model={model})")
        print("=" * 74, flush=True)
        t0 = time.time()
        r = subprocess.run(build_cmd(name, model, ov), cwd=ROOT)
        dt = time.time() - t0
        results.append((name, r.returncode == 0, round(dt / 60, 1)))
        print(f"[{name}] 退出码 {r.returncode}，耗时 {dt/60:.1f} 分钟", flush=True)

    print("\n" + "=" * 74)
    print("队列汇总")
    print("=" * 74)
    for name, ok, minutes in results:
        print(f"  {name:<20s} {'完成' if ok else '失败':<4s}  用时 {minutes} 分钟")
    print("\n结果见各实验目录下的 result.json")
    print("判别要点：与 E3 的 gc10_dpsam 18.59 比较 → 解冻收益为正即为大数据区制，"
          "为负即为小数据区制")


if __name__ == "__main__":
    main()
