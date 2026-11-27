# -*- coding: utf-8 -*-
"""
DP-SAM 完整实验编排（tools/run_experiments.py）
=============================================================================
在真实数据集上依次执行：
    Phase 1  基线实验：完整 DP-SAM × 三个数据集
    Phase 2  表 6 消融：逐项累加组件 A→F（在 NEU-Seg 上）
    Phase 3  表 7 消融：LoRA 设计对比 L1→L6（在 NEU-Seg 上）

设计要点
-----------------------------------------------------------------------------
· **每个实验起一个独立子进程**调用 tools/train.py。
  这样每个实验结束后显存被操作系统完整回收，避免长时间编排时
  显存碎片累积导致的后续实验 OOM；同时也让单个实验失败不影响其余实验。
· 训练脚本会把 config.json / history.json / result.json 写到各自输出目录，
  本脚本只负责调度与汇总，不重复实现训练逻辑。
· 所有实验的分辨率/批大小等超参集中定义在 EXP_DEFAULTS，便于统一调整。

用法：
    python tools/run_experiments.py --phase all --epochs 30
    python tools/run_experiments.py --phase baseline --datasets NEU-Seg
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from _common import DATASET_DEFAULTS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# 每个数据集推荐的训练超参（由 tools/benchmark.py 实测后确定，
# 目标是在 RTX 4070 Laptop 8GB 显存上取得最高吞吐并保留 1GB 余量给评估）
#
# 决策依据（256 batch8 在 benchmark 中达到 30.68 img/s @ 2512 MB；
#          512 batch8 触达显存墙下降到 1.45 img/s @ 7831 MB）：
# · 256 分辨率 / batch=8 是综合最优——吞吐高且显存占用稳定在 50% 以下，
#   留出充分余量给 LoRA 反向传播和评估时的额外激活缓存。
# · GC10-DET 原图尺寸 2048×1000，过度下采样到 256 会损失细节；
#   但显存约束下 512 batch8 已被证实不实用，batch=4+256 是更稳的选择。
EXP_DEFAULTS = {
    "NEU-Seg": {"image_size": 256, "batch_size": 8},
    "Magnetic-Tile": {"image_size": 256, "batch_size": 8},
    "GC10-DET": {"image_size": 256, "batch_size": 4},
}

# 表 6：逐项累加组件的消融方案
ABLATION6 = {
    "A": "基线：冻结 SAM 编码器 + 原生掩膜解码器 + 网格点提示",
    "B": "A + 输入自适应层 InputAdapter",
    "C": "B + LoRA 适配图像编码器",
    "D": "C + 缺陷提示自动生成 DPG",
    "E": "D + 多尺度门控解码器 MSG-Decoder",
    "F": "E + 边界感知损失（完整 DP-SAM）",
}

# 表 7：LoRA 设计对比
ABLATION7 = {
    "L1": "仅 q 投影，均匀秩 r=16",
    "L2": "仅 v 投影，均匀秩 r=16",
    "L3": "q + v 投影，均匀秩 r=16",
    "L4": "q + k + v + o 全投影，均匀秩 r=16",
    "L5": "q + v 投影，均匀秩 r=8",
    "L6": "q + v 投影，深度递减非对称秩 16→4（本文方案）",
}


# ----------------------------------------------------------------------------
def default_sam_ckpt() -> str:
    """定位官方 SAM 权重；找不到时返回空串由调用方报错。"""
    p = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
    return p if os.path.isfile(p) else ""


def run_one(name: str, dataset: str, output_dir: str, sam_ckpt: str,
            epochs: int, batch_size: int, image_size: int, lr: float,
            ablation: str = "", extra: list = None, num_workers: int = None,
            dry_run: bool = False) -> dict:
    """
    运行单个实验（独立子进程），返回结构化结果。

    Returns:
        dict: 含配置、指标、耗时；失败时含 'error' 字段。
    """
    cmd = [
        sys.executable, os.path.join(HERE, "train.py"),
        "--dataset", dataset,
        "--data-root", os.path.join("data", dataset),
        "--sam-ckpt", sam_ckpt,
        "--image-size", str(image_size),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--output", output_dir,
        "--num-workers", str(num_workers if num_workers is not None
                             else min(8, os.cpu_count() or 2)),
    ]
    if ablation:
        cmd += ["--ablation", ablation]
    if extra:
        cmd += extra

    print(f"\n{'=' * 72}\n[实验] {name}\n[命令] {' '.join(cmd[-14:])}\n{'=' * 72}",
          flush=True)

    if dry_run:
        return {"name": name, "dataset": dataset, "dry_run": True}

    os.makedirs(output_dir, exist_ok=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    elapsed = time.time() - t0

    # 保存完整日志，便于事后排查
    with open(os.path.join(output_dir, "run.log"), "w", encoding="utf-8") as f:
        f.write(proc.stdout or "")
        if proc.stderr:
            f.write("\n===== STDERR =====\n" + proc.stderr)

    result = {"name": name, "dataset": dataset, "ablation": ablation,
              "wall_time_s": round(elapsed, 1),
              "image_size": image_size, "batch_size": batch_size,
              "epochs": epochs, "lr": lr, "output_dir": output_dir}

    res_path = os.path.join(output_dir, "result.json")
    if os.path.isfile(res_path):
        with open(res_path, encoding="utf-8") as f:
            res = json.load(f)
        result.update({
            "best_mIoU": res.get("best_mIoU"),
            "total_params": res.get("total_params"),
            "trainable_params": res.get("trainable_params"),
            "trainable_ratio": res.get("trainable_ratio"),
            "history": res.get("history", []),
        })
        # 取最佳轮次的完整指标（含 Dice / BIoU / HD95）
        best = None
        for h in res.get("history", []):
            if "mIoU" in h and (best is None or h["mIoU"] > best.get("mIoU", -1)):
                best = h
        if best:
            result.update({k: best[k] for k in
                           ("mIoU", "mPA", "Dice", "BIoU", "HD95")
                           if k in best})
    else:
        result["error"] = "训练未产出 result.json"
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        result["error_tail"] = tail
        print(f"[失败] {name}：{result['error']}\n  " + "\n  ".join(tail), flush=True)

    if result.get("best_mIoU") is not None:
        print(f"[完成] {name}：mIoU {result['best_mIoU']:.2f}，"
              f"耗时 {elapsed:.0f}s", flush=True)
    return result


# ----------------------------------------------------------------------------
def summarize(results: list, out_path: str) -> str:
    """把所有实验结果渲染成 Markdown 表格。"""
    lines = ["| 实验 | 数据集 | mIoU | mPA | Dice | BIoU | HD95 | "
             "可训练参数(M) | 占比(%) | 耗时(s) |",
             "|------|--------|------|------|------|------|------|"
             "-------------|---------|---------|"]
    for r in results:
        if "mIoU" not in r:
            lines.append(f"| {r['name']} | {r['dataset']} | - | - | - | - | - | "
                         f"- | - | {r.get('wall_time_s', 0):.0f} |")
            continue
        tp = (r.get("trainable_params") or 0) / 1e6
        lines.append(
            f"| {r['name']} | {r['dataset']} | {r['mIoU']:.2f} | {r.get('mPA', 0):.2f} | "
            f"{r.get('Dice', 0):.2f} | {r.get('BIoU', 0):.2f} | {r.get('HD95', 0):.2f} | "
            f"{tp:.2f} | {r.get('trainable_ratio', 0):.2f} | {r.get('wall_time_s', 0):.0f} |")
    text = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser("DP-SAM 完整实验编排")
    p.add_argument("--sam-ckpt", type=str, default=default_sam_ckpt())
    p.add_argument("--output-dir", type=str, default="outputs/experiments")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=0, help="0=按数据集取推荐值")
    p.add_argument("--image-size", type=int, default=0, help="0=按数据集取推荐值")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--datasets", nargs="+",
                   default=["NEU-Seg", "Magnetic-Tile", "GC10-DET"])
    p.add_argument("--phase", default="all",
                   choices=["baseline", "ablation6", "ablation7", "all"])
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不实际执行")
    args = p.parse_args()

    if not args.sam_ckpt or not os.path.isfile(args.sam_ckpt):
        print("[错误] 未找到 SAM 权重，请用 --sam-ckpt 指定 "
              "sam_vit_b_01ec64.pth 的路径。")
        return 1

    os.makedirs(args.output_dir, exist_ok=True)
    env = {
        "timestamp": datetime.now().isoformat(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "platform": platform.platform(),
    }
    print("========== 实验环境 ==========")
    for k, v in env.items():
        print(f"  {k}: {v}")

    results = []

    # ---------------- Phase 1：基线 ----------------
    if args.phase in ("baseline", "all"):
        print("\n========== Phase 1：基线实验（完整 DP-SAM）==========")
        for ds in args.datasets:
            d = EXP_DEFAULTS.get(ds, {})
            results.append(run_one(
                name=f"DP-SAM 完整（{ds}）", dataset=ds,
                output_dir=os.path.join(args.output_dir, "baseline", ds),
                sam_ckpt=args.sam_ckpt, epochs=args.epochs,
                batch_size=args.batch_size or d.get("batch_size", 8),
                image_size=args.image_size or d.get("image_size", 512),
                lr=args.lr, num_workers=args.num_workers, dry_run=args.dry_run))

    # ---------------- Phase 2：表 6 ----------------
    if args.phase in ("ablation6", "all"):
        print("\n========== Phase 2：表 6 组件消融 ==========")
        ds = args.datasets[0]
        d = EXP_DEFAULTS.get(ds, {})
        for key, desc in ABLATION6.items():
            r = run_one(
                name=f"表6-{key}：{desc}", dataset=ds,
                output_dir=os.path.join(args.output_dir, "ablation6", key),
                sam_ckpt=args.sam_ckpt, epochs=args.epochs,
                batch_size=args.batch_size or d.get("batch_size", 8),
                image_size=args.image_size or d.get("image_size", 512),
                lr=args.lr, ablation=key, num_workers=args.num_workers,
                dry_run=args.dry_run)
            r["description"] = desc
            results.append(r)

    # ---------------- Phase 3：表 7 ----------------
    if args.phase in ("ablation7", "all"):
        print("\n========== Phase 3：表 7 LoRA 消融 ==========")
        ds = args.datasets[0]
        d = EXP_DEFAULTS.get(ds, {})
        for key, desc in ABLATION7.items():
            r = run_one(
                name=f"表7-{key}：{desc}", dataset=ds,
                output_dir=os.path.join(args.output_dir, "ablation7", key),
                sam_ckpt=args.sam_ckpt, epochs=args.epochs,
                batch_size=args.batch_size or d.get("batch_size", 8),
                image_size=args.image_size or d.get("image_size", 512),
                lr=args.lr, ablation=key, num_workers=args.num_workers,
                dry_run=args.dry_run)
            r["description"] = desc
            results.append(r)

    # ---------------- 汇总 ----------------
    table = summarize(results, os.path.join(args.output_dir, "results_table.md"))
    payload = {"environment": env, "experiments": results}
    with open(os.path.join(args.output_dir, "all_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n========== 结果汇总 ==========")
    print(table)
    print(f"\n[完成] 结构化结果：{os.path.join(args.output_dir, 'all_results.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
