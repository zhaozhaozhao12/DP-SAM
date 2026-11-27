# -*- coding: utf-8 -*-
"""
E7 标注效率实验（论文核心主表）
=============================================================================
目的：验证"标注越少，DP-SAM（冻结 SAM 主干）相对优势越大"这一核心假设。

设计：4 个标注比例 × 4 个模型，全部复用 run_generic.py 统一协议：
    · 比例：5% / 10% / 25% / 50%（100% 已由 E2 完成，直接读取对比）
    · 模型：dpsam（SAM 先验）/ unet（从零训练）/ deeplabv3_r50（ImageNet 先验）
           / segformer_b0（ImageNet 先验）
    · 子集：data.fewshot_ratio + 固定种子 42，所有模型用完全相同的子集
    · 协议：与 E2 完全一致（12ep / batch 8 / 同损失 / 同增强）

执行顺序：按比例升序（5% 先跑完 → 最早看到分水岭结论）。

断点续跑：result.json 存在则跳过。
用法：python tools/paper/run_e7.py [--dry-run]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable
RG = os.path.join(HERE, "run_generic.py")
OUT = os.path.join("outputs", "paper", "E7_label_efficient")
LOGD = os.path.join("outputs", "paper", "logs")
STATUS = os.path.join("outputs", "paper", "e7_status.json")

RATIOS = [0.05, 0.10, 0.25, 0.50]
MODELS = ["dpsam", "unet", "deeplabv3_r50", "segformer_b0"]
# 100% 结果直接引用 E2（同协议同种子）
E2_DIR = os.path.join("outputs", "paper", "E2_baseline")

EST_MIN = {0.05: 6, 0.10: 9, 0.25: 20, 0.50: 38}   # 每模型每比例粗估（分钟）


def pct(r):
    return f"{int(round(r * 100)):02d}"


def run_id(model, ratio):
    return f"E7_{model}_p{pct(ratio)}"


def out_dir(model, ratio):
    return os.path.join(OUT, f"{model}_p{pct(ratio)}")


def build_queue():
    q = []
    for ratio in RATIOS:                       # 比例升序 → 5% 最先出结果
        for model in MODELS:
            q.append(dict(
                id=run_id(model, ratio), model=model, ratio=ratio,
                est_min=EST_MIN[ratio],
                cmd=[PY, "-u", RG, "--model", model, "--dataset", "NEU-Seg",
                     "--epochs", "12", "--batch-size", "8", "--seed", "42",
                     "--out", out_dir(model, ratio),
                     "--overrides",
                     f"data.fewshot_ratio={ratio},data.seed=42"],
            ))
    return q


def save_status(st):
    with open(STATUS, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)


def run_one(q):
    os.makedirs(LOGD, exist_ok=True)
    log_path = os.path.join(LOGD, q["id"] + ".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"# cmd: {' '.join(q['cmd'])}\n")
        lf.flush()
        p = subprocess.Popen(q["cmd"], cwd=ROOT, stdout=lf,
                             stderr=subprocess.STDOUT, env=env)
        # 前台等待（E7 单任务短，无需异步轮询）
        rc = p.wait()
    return rc, log_path


def aggregate():
    """汇总 E7 + E2(100%) 为论文主表，输出结论判据。"""
    rows = {}
    for model in MODELS:
        rows[model] = {}
        # 100% 来自 E2
        e2 = os.path.join(E2_DIR, model, "result.json")
        if os.path.isfile(e2):
            with open(e2, encoding="utf-8") as f:
                d = json.load(f)
            rows[model][1.0] = d.get("test", {}).get("mIoU")
        for ratio in RATIOS:
            rp = os.path.join(out_dir(model, ratio), "result.json")
            if os.path.isfile(rp):
                with open(rp, encoding="utf-8") as f:
                    d = json.load(f)
                rows[model][ratio] = d.get("test", {}).get("mIoU")

    print("\n" + "=" * 78)
    print("E7 标注效率主表（test 集 mIoU，%）")
    header = "模型            " + "".join(
        [f"{int(r*100):>6}%" for r in RATIOS]) + f"{'100%':>7}"
    print(header)
    print("-" * 78)
    for model in MODELS:
        cells = []
        for ratio in RATIOS:
            v = rows[model].get(ratio)
            cells.append(f"{v:>6.1f}" if v is not None else "     -")
        v100 = rows[model].get(1.0)
        if v100 is not None:
            cells.append(f"{v100:>7.1f}")
        print(f"{model:<16s}" + "".join(cells))
    print("=" * 78)

    # 判据：每个比例下 DP-SAM 的排名
    print("\n判据检查（DP-SAM 在各比例下的相对位置）：")
    verdict = {}
    for ratio in RATIOS:
        vals = {m: rows[m].get(ratio) for m in MODELS if rows[m].get(ratio) is not None}
        if "dpsam" not in vals or len(vals) < 3:
            verdict[ratio] = "数据不足"
            continue
        rank = sorted(vals.values(), reverse=True).index(vals["dpsam"]) + 1
        gap = max(vals.values()) - vals["dpsam"]
        ok = vals["dpsam"] >= max(vals.values()) - 2.0
        verdict[ratio] = (f"第{rank}名 / 距最优 {gap:.2f} pt "
                          f"{'✓ 通过' if ok else '✗ 未过 2pt 线'}")
        print(f"  {int(ratio*100):>3}%: {verdict[ratio]}")
    return rows, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate()
        return

    Q = build_queue()
    print(f"[Plan] E7 共 {len(Q)} 个实验（4 比例 × 4 模型），"
          f"预估 {sum(EST_MIN[r] for r in RATIOS) * len(MODELS)} 分钟")

    if args.dry_run:
        for q in Q:
            print(f"  {q['id']:<24s} ~{q['est_min']}min  {' '.join(q['cmd'][6:])}")
        return

    # 断点续跑
    status = {}
    if os.path.isfile(STATUS):
        with open(STATUS, encoding="utf-8") as f:
            status = json.load(f)

    t0 = time.time()
    done_cnt = 0
    for i, q in enumerate(Q):
        if os.path.isfile(os.path.join(out_dir(q["model"], q["ratio"]), "result.json")):
            print(f"[{i+1}/{len(Q)}] 跳过（已完成）{q['id']}")
            done_cnt += 1
            continue

        est = q["est_min"]
        eta = datetime.now() + timedelta(minutes=est)
        print(f"\n[{i+1}/{len(Q)}] 开始 {q['id']}  预计 ~{est} min  -> "
              f"{eta.strftime('%H:%M')}", flush=True)
        status[q["id"]] = {"state": "running",
                           "start": datetime.now().isoformat(timespec="seconds")}
        save_status(status)

        t1 = time.time()
        rc, log_path = run_one(q)
        dt = (time.time() - t1) / 60.0
        ok = rc == 0 and os.path.isfile(
            os.path.join(out_dir(q["model"], q["ratio"]), "result.json"))
        status[q["id"]].update({
            "state": "done" if ok else "failed",
            "minutes": round(dt, 1), "returncode": rc,
            "end": datetime.now().isoformat(timespec="seconds"),
            "log": os.path.relpath(log_path, ROOT),
        })
        save_status(status)
        done_cnt += 1
        print(f"      完成状态：{'成功' if ok else '失败'} | 用时 {dt:.1f} min | "
              f"累计 {done_cnt}/{len(Q)}", flush=True)

        # 每完成一个比例组（4 个模型）立即打印阶段汇总
        if all(os.path.isfile(os.path.join(out_dir(m, q["ratio"]), "result.json"))
               for m in MODELS):
            try:
                rows, _ = aggregate()
            except Exception as e:
                print(f"[Aggregate] 阶段汇总失败：{e}")

    print(f"\n[All] 总耗时 {(time.time()-t0)/60:.1f} min")
    rows, verdict = aggregate()

    # 最终汇总落盘
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": {m: {str(k): v for k, v in d.items()}
                            for m, d in rows.items()},
                   "verdict": {str(k): v for k, v in verdict.items()}},
                  f, ensure_ascii=False, indent=2)
    print(f"[Done] 汇总已写入 {os.path.join(OUT, 'summary.json')}")


if __name__ == "__main__":
    main()
