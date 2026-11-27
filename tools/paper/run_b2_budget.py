# -*- coding: utf-8 -*-
"""
实验 B2：目标域标注预算阶梯（新论文核心投入）
=============================================================================
问题
-----------------------------------------------------------------------------
B0 已经证明：**零样本跨域时 SAM 系保持率全面高于 CNN 系**（6/6 方向，1.06–6.55×），
且 **PEFT(LoRA) 比全参微调更抗迁移**（6/6 方向）。
但同域结论恰好相反：全参恒优 +2.70~+4.26、LR-ASPP 精度最高。

于是真正的论文问题是：

    给目标产线标注的数据从 0% 增加到 100%，
    「SAM 更抗迁移」的优势**在哪个预算点上被「CNN 同域更强」反超**？

这个翻转点 b* 就是本文的核心量化输出。

设计
-----------------------------------------------------------------------------
· 方向 S→T：用 S 上训好的 checkpoint **热启动**，在 T 的 b% 训练数据上继续训练
· 热启动的实现：目标头按 **二值**（num_classes=2）重建，加载源 ckpt 时
  用 shape 过滤 —— 与类别数相关的头参数形状不匹配会被自动跳过，
  其余（编码器 / 适配器 / DPG / 解码器主体 / 骨干）全部继承
· 预算 b ∈ {5%, 10%, 25%, 50%, 100%}；**epoch 固定 12**
  （让总步数随标注量缩放，这才是"标注预算"的含义）
· 早停一律关闭（early_stop_patience=999）——A5 已证明 patience 早停对 SAM 系
  是 −5.22 mIoU 的伪影
· 评测：目标域测试集，二值（背景 vs 缺陷），主指标 **defect-IoU**

用法
-----------------------------------------------------------------------------
    python -u tools/paper/run_b2_budget.py                    # 默认：NEU→MT 全预算阶梯
    python -u tools/paper/run_b2_budget.py --dirs neu2gc      # 指定方向
    python -u tools/paper/run_b2_budget.py --budgets 0.05,0.5 # 冒烟
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

OUT = os.path.join("outputs", "paper", "B2_budget")

# 源 checkpoint（与 B0 同源）
SOURCE_CKPT = {
    ("NEU-Seg", "dpsam"): "outputs/paper/A3_epoch_budget/dpsam_e24/best.pth",
    ("NEU-Seg", "lraspp_mbv3"): "outputs/paper/A3_epoch_budget/lraspp_mbv3_e24/best.pth",
    ("Magnetic-Tile", "dpsam"): "outputs/paper/A4_mt_budget/dpsam_e24/best.pth",
    ("Magnetic-Tile", "lraspp_mbv3"): "outputs/paper/A4_mt_budget/lraspp_mbv3_e24/best.pth",
    ("GC10-DET", "dpsam"): "outputs/paper/E3_transfer/gc10_dpsam/best.pth",
    ("GC10-DET", "lraspp_mbv3"): "outputs/paper/A6_gc10/lraspp_mbv3_e12/best.pth",
}

DIRECTIONS = {
    "neu2mt": ("NEU-Seg", "Magnetic-Tile"),
    "neu2gc": ("NEU-Seg", "GC10-DET"),
    "mt2neu": ("Magnetic-Tile", "NEU-Seg"),
    "mt2gc": ("Magnetic-Tile", "GC10-DET"),
    "gc2neu": ("GC10-DET", "NEU-Seg"),
    "gc2mt": ("GC10-DET", "Magnetic-Tile"),
}

MODELS = ["dpsam", "lraspp_mbv3"]
BUDGETS = [0.05, 0.10, 0.25, 0.50, 1.00]

# 每轮大致耗时（分钟，12 epochs，100% 数据），用于排期估算
COST = {("NEU-Seg", "dpsam"): 72, ("NEU-Seg", "lraspp_mbv3"): 57,
        ("Magnetic-Tile", "dpsam"): 38, ("Magnetic-Tile", "lraspp_mbv3"): 32,
        ("GC10-DET", "dpsam"): 202, ("GC10-DET", "lraspp_mbv3"): 111}


def build_cmd(src, tgt, model, budget, epochs=12, seed=42):
    ckpt = SOURCE_CKPT[(src, model)]
    name = f"{src.split('-')[0].lower()}2{tgt.split('-')[0].lower()}_{model}_b{int(budget*100):03d}"
    overrides = [
        "data.num_classes=2",
        "data.binary_defects=True",
        f"data.fewshot_ratio={budget}",
        "data.subsample_seed=42",
        "train.early_stop_patience=999",
    ]
    return [
        sys.executable, os.path.join(HERE, "run_generic.py"),
        "--model", model,
        "--dataset", tgt,
        "--epochs", str(epochs),
        "--batch-size", "8",
        "--image-size", "256",
        "--lr", "5e-4",
        "--seed", str(seed),
        "--ckpt", ckpt,
        "--out", os.path.join(OUT, name),
        "--overrides", ",".join(overrides),
    ], name


def main():
    ap = argparse.ArgumentParser("B2 目标域标注预算阶梯")
    ap.add_argument("--dirs", type=str, default="neu2mt")
    ap.add_argument("--models", type=str, default=",".join(MODELS))
    ap.add_argument("--budgets", type=str, default="")
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()

    dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    budgets = ([float(x) for x in args.budgets.split(",")]
               if args.budgets else BUDGETS)

    jobs = []
    for d in dirs:
        src, tgt = DIRECTIONS[d]
        for m in models:
            for b in budgets:
                cmd, name = build_cmd(src, tgt, m, b, args.epochs)
                jobs.append((d, src, tgt, m, b, name, cmd))

    est = sum(COST[(t, m)] * b for _, _, t, m, b, _, _ in jobs) / 60
    print(f"[B2] 队列 {len(jobs)} 组 | 方向 {dirs} | 预算 {budgets}")
    print(f"[B2] 预估总耗时 ≈ {est:.1f} 小时（按 12ep / 100% 线性外推）")
    print(f"[B2] 输出目录 {OUT}\n", flush=True)

    results = []
    for i, (d, src, tgt, m, b, name, cmd) in enumerate(jobs, 1):
        print("=" * 74)
        print(f"[{i}/{len(jobs)}] {name}   ({src} → {tgt}, budget {b:.0%})")
        print("=" * 74, flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        dt = (time.time() - t0) / 60
        results.append((name, r.returncode == 0, round(dt, 1)))
        print(f"[{name}] 退出码 {r.returncode}，耗时 {dt:.1f} 分钟\n", flush=True)

    print("=" * 74)
    print("队列汇总")
    print("=" * 74)
    for name, ok, minutes in results:
        print(f"  {name:<34s} {'完成' if ok else '失败':<4s}  {minutes} 分钟")
    print("\n下一步：python tools/paper/analyze_b2_crossing.py → 计算翻转点 b*")


if __name__ == "__main__":
    main()
