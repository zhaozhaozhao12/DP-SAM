# -*- coding: utf-8 -*-
"""
I 系列成像实验队列（tools/run_i_series.py）
=============================================================================
串行执行「7 个主对比模型 × 全部退化算子与档位」的评估。

设计要点
-----------------------------------------------------------------------------
· **每个模型起一个独立子进程**调用 tools/eval_corrupt.py。
  这样模型之间显存被操作系统完整回收，避免长队列中的碎片累积；
  同时单个模型失败不影响其余模型（容错继续，结束汇总）。
· 子进程内部「模型只加载一次，跑完 48 个退化档」，
  省掉 300 余次重复的模型加载开销。
· 权重全部来自已完成的 E2_baseline / E3_transfer，**不训练、只推理**。

用法
-----------------------------------------------------------------------------
    python tools/run_i_series.py                      # 全部模型 × 全部档位
    python tools/run_i_series.py --models dpsam       # 只跑一个
    python tools/run_i_series.py --datasets NEU-Seg
    python tools/run_i_series.py --corrupt illumination --level all
"""

import os
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PY = sys.executable
ROOT = os.path.dirname(HERE)

SAM_CKPT = "weights/sam_vit_b_01ec64.pth"
CKPT_ROOT = "outputs/paper/E2_baseline"

# 与主对比 Table 6 一致的 7 个模型
MODELS = ["dpsam", "unet", "fcn_r50", "deeplabv3_r50",
          "deeplabv3_mbv3", "lraspp_mbv3", "segformer_b0"]


def ckpt_path(model, dataset):
    """
    定位已训练权重。

    E2_baseline 在 NEU-Seg 上训练了全部 7 个模型；E3_transfer 在
    Magnetic-Tile / GC10-DET 上只跑了 dpsam 与 deeplabv3_r50。
    其余模型在其他数据集上没有可用权重，直接跳过而不是拿 NEU-Seg
    的权重去测别的分布 —— 那会得到无意义的跨域数字。
    """
    if dataset == "NEU-Seg":
        return os.path.join(CKPT_ROOT, model, "best.pth")
    mp = {"dpsam": "dpsam", "deeplabv3_r50": "deeplabv3_r50"}
    sub = {"Magnetic-Tile": "mt", "GC10-DET": "gc10"}.get(dataset, "")
    if model in mp:
        return os.path.join(CKPT_ROOT.replace("E2_baseline", "E3_transfer"),
                            f"{sub}_{mp[model]}", "best.pth")
    return None


def main():
    import argparse
    p = argparse.ArgumentParser("I 系列成像实验队列")
    p.add_argument("--models", type=str, default="", help="逗号分隔；空表示全部")
    p.add_argument("--datasets", type=str, default="NEU-Seg")
    p.add_argument("--corrupt", type=str, default="all")
    p.add_argument("--level", type=str, default="all")
    p.add_argument("--save-dir", type=str, default="outputs/paper/I")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--probe-n", type=int, default=20)
    p.add_argument("--prep", type=str, default="",
                   help="前置算子，透传给 eval_corrupt.py，如 'unsharp:1.0'")
    p.add_argument("--prep-tag", type=str, default="prep",
                   help="同时透传；用于把结果与无前置算子的基线分开存放")
    args = p.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()] or MODELS
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    jobs = []
    for ds in datasets:
        for m in models:
            ck = ckpt_path(m, ds)
            if ck is None:
                print(f"[SKIP] {m} @ {ds}：没有在该数据集上训练过的权重")
                continue
            if not os.path.isfile(os.path.join(ROOT, ck)):
                print(f"[SKIP] {m} @ {ds}：权重不存在 {ck}")
                continue
            jobs.append((ds, m, ck))

    print("=" * 74)
    print(f"I 系列实验队列：{len(jobs)} 个作业 | "
          f"退化={args.corrupt}/{args.level} | 开始 {datetime.now():%H:%M:%S}")
    print("=" * 74)

    ok, failed, t_all = [], [], time.time()
    for i, (ds, m, ck) in enumerate(jobs, 1):
        cmd = [PY, os.path.join(HERE, "eval_corrupt.py"),
               "--dataset", ds, "--model", m, "--ckpt", ck,
               "--corrupt", args.corrupt, "--level", args.level,
               "--save-dir", args.save_dir, "--per-image",
               "--batch-size", str(args.batch_size),
               "--probe-n", str(args.probe_n)]
        if m == "dpsam":
            cmd += ["--sam-ckpt", SAM_CKPT]
        if args.prep:
            cmd += ["--prep", args.prep, "--prep-tag", args.prep_tag]

        print(f"\n[{i}/{len(jobs)}] {m} @ {ds}  ({datetime.now():%H:%M:%S})",
              flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        dt = time.time() - t0
        if r.returncode == 0:
            ok.append((ds, m, dt))
            print(f"[OK] {m} @ {ds} 完成，用时 {dt / 60:.1f} min", flush=True)
        else:
            failed.append((ds, m, r.returncode))
            print(f"[FAIL] {m} @ {ds} 退出码 {r.returncode}", flush=True)

    print("\n" + "=" * 74)
    print(f"队列结束，总耗时 {(time.time() - t_all) / 60:.1f} min")
    print(f"成功 {len(ok)} / {len(jobs)}")
    for ds, m, dt in ok:
        print(f"  OK   {m} @ {ds}  {dt / 60:.1f} min")
    if failed:
        print(f"失败 {len(failed)} 项：")
        for ds, m, rc in failed:
            print(f"  FAIL {m} @ {ds}  退出码 {rc}")
    print("=" * 74)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
