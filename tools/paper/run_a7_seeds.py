# -*- coding: utf-8 -*-
"""
实验 A7：第二种子（seed 123）重复——给关键差距一个置信区间
=============================================================================
背景（为什么现在必须做）：
    A1–A6 的全部结论都建立在 **单一种子 seed 42** 上。而两份文档已经指出
    这带来的风险不对等：

        · NEU-Seg 的校正后残余只有 **−1.20**（vs DeepLabV3）与 **−1.05**
          （vs LR-ASPP）。E6 实测 DP-SAM 的种子标准差约 ±0.38，
          即残余落在与噪声同量级——这个数目前**无法区分于随机抖动**。
        · Magnetic-Tile 的残余高达 **−33.76**，但其测试集仅 139 张，
          且该数据集上的方差从未评估过。
        · 正文 §4.5 已明确承诺 "the main comparison additionally at seed 123"，
          §5.6 更断言所有差异超过种子噪声 16 倍以上。
          新增章节若只有 seed 42，会与自己的复现承诺**自相矛盾**。

    因此 A7 是整个实验链条上最后一道未闭合的口子，也是最小代价、最高收益的
    一次补测。

设计（以「对称配对」为原则）：
    对每个承载论文核心断言的对照，**两侧模型都要补 seed 123**，否则无法给出
    配对差值的置信区间。

    Magnetic-Tile（每论最便宜，约 3.2 min/epoch）：
        1. mt_lraspp_mbv3_e24_s123    轻量 CNN 参考（残余 −33.76 的一端）
        2. mt_samfull_e24_s123        SAM-Full，主干 lr 1e-4，关闭早停
        3. mt_dpsam_e24_s123          DP-SAM（LoRA 冻结）基线端

    NEU-Seg（约 6.5–8 min/epoch）：
        4. neu_samfull_e24_s123       SAM-Full（残余 −1.20 的一端）
        5. neu_deeplabv3_r50_e24_s123 DeepLabV3-R50（最强 CNN）
        6. neu_lraspp_mbv3_e24_s123   LR-ASPP-MBV3（残余 −1.05 的一端）
        7. neu_dpsam_e24_s123         DP-SAM 基线端（补齐「解冻收益恒定」断言）

配置一致性保证：
    · 数据划分**不受训练 seed 影响**——三个数据集的 ImageSets/Segmentation/
      {train,val,test}.txt 已缓存，`_split()` 优先读文件、不重新洗牌。
      因此种子差异只反映初始化 / 数据加载顺序 / 增强抖动。
    · SAM-Full 一律 `train_encoder=True, lora.enabled=False, train_lora=False,
      lr_backbone_scale=0.2`（主干 lr 1e-4），与 A1/A5 同协议。
    · **全部关闭早停** `early_stop_patience=999`：A5 已证明 patience=10 会在
      第 16 轮掐断 SAM-Full，造成 −5.22 的伪影。此处必须与 seed 42 对照组一致。

用法：
    python tools/paper/run_a7_seeds.py            # 顺序跑完 7 组（约 14.2 h）
    python tools/paper/run_a7_seeds.py --mt-only  # 只跑 MT 三组（约 3.6 h）
    已完成的组会自动跳过（可安全断点续跑）
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

OUT = "outputs/paper/A7_seeds"
SEED = 123

# SAM-Full 的固定 override（与 A1 / A5 完全同一口径）
SAM_FULL_OV = [
    "train.train_encoder=True",
    "lora.enabled=False",
    "train.train_lora=False",
    "train.lr_backbone_scale=0.2",    # 5e-4 × 0.2 = 主干 lr 1e-4
    "train.early_stop_patience=999",  # 关闭早停，避免 A5 发现的伪影
]

RUNS = [
    # (名称, 数据集, 模型, epochs, overrides)
    ("mt_lraspp_mbv3_e24_s123", "Magnetic-Tile", "lraspp_mbv3", 24,
     ["train.early_stop_patience=999"]),
    ("mt_samfull_e24_s123", "Magnetic-Tile", "dpsam", 24, SAM_FULL_OV),
    ("mt_dpsam_e24_s123", "Magnetic-Tile", "dpsam", 24,
     ["train.early_stop_patience=999"]),

    ("neu_samfull_e24_s123", "NEU-Seg", "dpsam", 24, SAM_FULL_OV),
    ("neu_deeplabv3_r50_e24_s123", "NEU-Seg", "deeplabv3_r50", 24,
     ["train.early_stop_patience=999"]),
    ("neu_lraspp_mbv3_e24_s123", "NEU-Seg", "lraspp_mbv3", 24,
     ["train.early_stop_patience=999"]),
    ("neu_dpsam_e24_s123", "NEU-Seg", "dpsam", 24,
     ["train.early_stop_patience=999"]),
]


def build_cmd(name, dataset, model, epochs, overrides):
    return [
        sys.executable,
        os.path.join(HERE, "run_generic.py"),
        "--model", model,
        "--dataset", dataset,
        "--epochs", str(epochs),
        "--batch-size", "8",
        "--image-size", "256",
        "--lr", "5e-4",
        "--seed", str(SEED),
        "--out", os.path.join(OUT, name),
        "--overrides", ",".join(overrides),
    ]


def main():
    mt_only = "--mt-only" in sys.argv
    runs = [r for r in RUNS if not mt_only or r[0].startswith("mt_")]

    print(f"[A7] 第二种子重复：seed = {SEED}，共 {len(runs)} 组 × 24 epochs")
    print("[A7] 数据划分固定（读 ImageSets 缓存），seed 只影响训练随机性")
    print("[A7] SAM-Full 主干 lr = 1e-4；全部关闭早停")
    print(f"[A7] 输出目录：{OUT}\n")

    results = []
    t_start = time.time()
    for i, (name, dataset, model, epochs, ov) in enumerate(runs, start=1):
        out_dir = os.path.join(ROOT, OUT, name, "result.json")
        if os.path.isfile(out_dir):
            print(f"[{i}/{len(runs)}] {name} —— 已有结果，跳过", flush=True)
            results.append((name, True, 0.0))
            continue

        print("=" * 74)
        print(f"[{i}/{len(runs)}] {name}  ({dataset} / {model} / seed {SEED})")
        print("=" * 74, flush=True)
        t0 = time.time()
        r = subprocess.run(build_cmd(name, dataset, model, epochs, ov), cwd=ROOT)
        dt = time.time() - t0
        results.append((name, r.returncode == 0, round(dt / 60, 1)))
        print(f"[{name}] 退出码 {r.returncode}，耗时 {dt/60:.1f} 分钟", flush=True)

    print("\n" + "=" * 74)
    print(f"队列汇总（总耗时 {(time.time()-t_start)/60:.1f} 分钟）")
    print("=" * 74)
    for name, ok, minutes in results:
        tag = "完成" if ok else "失败"
        extra = "" if minutes else "（已跳过）"
        print(f"  {name:<30s} {tag:<4s}  用时 {minutes} 分钟{extra}")

    print("\n结果见各实验目录下的 result.json")
    print("核对要点：")
    print("  1. NEU-Seg：SAM-Full vs DeepLabV3 / LR-ASPP 的残余是否仍为负且量级稳定")
    print("  2. MT：残余 −33.76 的种子抖动有多大（测试集仅 139 张）")
    print("  3. 解冻收益是否仍不变号（NEU +3.19 / MT +2.85）")


if __name__ == "__main__":
    main()
