# -*- coding: utf-8 -*-
"""
论文实验总编排器（后台顺序执行）
=============================================================================
设计原则：
  · 每个实验以**独立子进程**运行：显存被操作系统完整回收，避免长时间运行
    时的显存碎片累积；单个实验失败不影响后续实验。
  · 已完成实验（result.json 存在）自动跳过 → 中断后可原样续跑。
  · 每次状态写入 outputs/paper/queue_status.json，含累计耗时、剩余预估、
    完成时间估计（按最近 3 个实验的实际速度线性外推）。
  · 按「对投稿的重要性」排序：测试集指标 → 主对比表 → 跨数据集泛化
    → 组件消融 → LoRA 设计消融 → 显著性复现实验 → 图表汇总。

用法：
    python tools/paper/run_all.py                       # 跑完整队列
    python tools/paper/run_all.py --only E1,E2          # 只跑前缀匹配的实验
    python tools/paper/run_all.py --dry-run             # 只打印计划与预估
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
OUT = os.path.join(ROOT, "outputs", "paper")
LOGDIR = os.path.join(OUT, "logs")
STATUS = os.path.join(OUT, "queue_status.json")

RG = os.path.join("tools", "paper", "run_generic.py")


def common(model, out, **kw):
    """构造 run_generic 命令行参数 + 该实验的输出子目录。"""
    cmd = [PY, "-u", RG, "--model", model, "--out", os.path.join("outputs", "paper", out)]
    for k, v in kw.items():
        key = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                cmd.append(key)
        else:
            cmd += [key, str(v)]
    return cmd, out


def mk(_id, group, name, est, model, out, **kw):
    cmd, out_rel = common(model, out, **kw)
    return dict(id=_id, group=group, name=name, est_min=est, cmd=cmd, out=out_rel)


# --------------------------------------------------------------------------- #
#  实验队列（顺序即优先级）
# --------------------------------------------------------------------------- #
def build_queue():
    Q = []

    # ---------- E1：现有最佳权重的测试集正式指标 ----------
    Q.append(mk("E1a_phase2_test", "E1", "Phase2 最佳权重 @test", 25,
                "dpsam", "E1_final/phase2", dataset="NEU-Seg",
                eval_only=True, tta=True,
                ckpt="outputs/phase2_tversky/best.pth", split="test"))
    Q.append(mk("E1b_phase4_test", "E1", "Phase4 最佳权重 @test", 25,
                "dpsam", "E1_final/phase4", dataset="NEU-Seg",
                eval_only=True, tta=True,
                ckpt="outputs/phase4_inclusion/best.pth", split="test"))

    # ---------- E2：主对比表（同划分 / 同增强 / 同损失 / 同 epoch 预算）----------
    E2 = [
        ("lraspp_mbv3", 8, 12, 12),
        ("deeplabv3_mbv3", 8, 12, 15),
        ("segformer_b0", 8, 12, 15),
        ("unet", 8, 12, 35),
        ("deeplabv3_r50", 8, 12, 25),
        ("fcn_r50", 4, 12, 35),
    ]
    for m, bs, ep, est in E2:
        Q.append(mk(f"E2_{m}", "E2", f"基线 {m}（12ep）", est, m,
                    f"E2_baseline/{m}", dataset="NEU-Seg", epochs=ep,
                    batch_size=bs, seed=42))
    Q.append(mk("E2_dpsam", "E2", "DP-SAM 完整模型（12ep，同协议）", 90,
                "dpsam", "E2_baseline/dpsam", dataset="NEU-Seg",
                epochs=12, batch_size=8, seed=42))

    # ---------- E3：跨数据集泛化（补齐论文宣称的 3 个数据集）----------
    Q.append(mk("E3a_mt_dpsam", "E3", "Magnetic-Tile / DP-SAM", 50, "dpsam",
                "E3_transfer/mt_dpsam", dataset="Magnetic-Tile",
                epochs=15, batch_size=8, seed=42))
    Q.append(mk("E3b_mt_deeplab", "E3", "Magnetic-Tile / DeepLabV3-R50", 20,
                "deeplabv3_r50", "E3_transfer/mt_deeplabv3_r50",
                dataset="Magnetic-Tile", epochs=15, batch_size=8, seed=42))
    Q.append(mk("E3c_gc10_dpsam", "E3", "GC10-DET / DP-SAM", 110, "dpsam",
                "E3_transfer/gc10_dpsam", dataset="GC10-DET",
                epochs=12, batch_size=4, seed=42))
    Q.append(mk("E3d_gc10_deeplab", "E3", "GC10-DET / DeepLabV3-R50", 45,
                "deeplabv3_r50", "E3_transfer/gc10_deeplabv3_r50",
                dataset="GC10-DET", epochs=12, batch_size=4, seed=42))

    # ---------- E4：组件消融（论文表 6，统一 8 epoch 预算）----------
    for v, est in [("A", 25), ("B", 25), ("C", 45), ("D", 55), ("E", 65), ("F", 65)]:
        Q.append(mk(f"E4_ablation_{v}", "E4", f"消融变体 {v}（8ep）", est, "dpsam",
                    f"E4_ablation/{v}", dataset="NEU-Seg", variant=v,
                    epochs=8, batch_size=8, seed=42))

    # ---------- E5：LoRA 设计消融（论文表 7）----------
    for v, est in [("L3", 65), ("L4", 70), ("L5", 65)]:
        Q.append(mk(f"E5_lora_{v}", "E5", f"LoRA 配置 {v}（8ep）", est, "dpsam",
                    f"E5_lora/{v}", dataset="NEU-Seg", variant=v,
                    epochs=8, batch_size=8, seed=42))

    # ---------- E6：多随机种子复现（统计显著性）----------
    Q.append(mk("E6a_seed123_dpsam", "E6", "DP-SAM seed=123", 90, "dpsam",
                "E6_seed/dpsam_s123", dataset="NEU-Seg", epochs=12,
                batch_size=8, seed=123))
    Q.append(mk("E6b_seed123_deeplab", "E6", "DeepLabV3-R50 seed=123", 25,
                "deeplabv3_r50", "E6_seed/deeplabv3_r50_s123",
                dataset="NEU-Seg", epochs=12, batch_size=8, seed=123))

    return Q


def load_status():
    if os.path.isfile(STATUS):
        try:
            with open(STATUS, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_status(st):
    os.makedirs(OUT, exist_ok=True)
    with open(STATUS, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)


def fmt(td):
    return str(timedelta(seconds=int(td)))[:-3]


def main():
    ap = argparse.ArgumentParser("论文实验编排器")
    ap.add_argument("--only", type=str, default="", help="只跑这些 group/id 前缀，逗号分隔")
    ap.add_argument("--skip", type=str, default="", help="跳过这些 id 前缀，逗号分隔")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(LOGDIR, exist_ok=True)
    Q = build_queue()
    only = [s for s in args.only.split(",") if s]
    skip = [s for s in args.skip.split(",") if s]
    if only:
        Q = [q for q in Q if any(q["id"].startswith(s) or q["group"] == s for s in only)]
    if skip:
        Q = [q for q in Q if not any(q["id"].startswith(s) for s in skip)]

    status = load_status()
    t_start_all = time.time()
    print(f"[Plan] 共 {len(Q)} 个实验，预估 {sum(q['est_min'] for q in Q)} 分钟 "
          f"（首轮估算，后续按实测速度修正）")
    for q in Q:
        print(f"   - {q['id']:<24s} {q['name']:<34s} ~{q['est_min']} min")
    if args.dry_run:
        return

    durations = []
    for i, q in enumerate(Q, 1):
        outdir = os.path.join(OUT, q["out"])
        result_path = os.path.join(outdir, "result.json")
        if status.get(q["id"], {}).get("state") == "done" and os.path.isfile(result_path):
            print(f"\n[{i}/{len(Q)}] 跳过（已完成）{q['id']}")
            continue

        log_path = os.path.join(LOGDIR, q["id"] + ".log")
        print(f"\n[{i}/{len(Q)}] 开始 {q['id']}  {q['name']}  预计 ~{q['est_min']} min"
              f"  -> {datetime.now().strftime('%H:%M:%S')}")
        status[q["id"]] = {"name": q["name"], "state": "running",
                           "start": datetime.now().isoformat(timespec="seconds"),
                           "est_min": q["est_min"]}
        save_status(status)

        env = dict(os.environ)
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        env["PYTHONUNBUFFERED"] = "1"
        t0 = time.time()
        rc = 0
        try:
            with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
                proc = subprocess.Popen(q["cmd"], cwd=ROOT, env=env,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8",
                                        errors="replace", bufsize=1)
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    if line.startswith("[Epoch") or line.startswith("[Eval]") \
                            or line.startswith("[Train] 完成") or "[CKPT]" in line:
                        print("      " + line.rstrip())
                proc.wait()
                rc = proc.returncode
        except Exception as e:
            rc = -1
            print(f"      [异常] {e}")

        dt = (time.time() - t0) / 60.0
        ok = (rc == 0) and os.path.isfile(result_path)
        # 记录错误信息（失败任务不影响后续执行）
        if not ok:
            err_tail = []
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
                    for ln in lf:
                        if "Error" in ln or "error" in ln or "Traceback" in ln \
                                or "Exception" in ln or "Trace" in ln:
                            err_tail.append(ln.rstrip())
            except Exception:
                pass
            err_msg = err_tail[-1][:300] if err_tail else f"returncode={rc}"
            print(f"      [失败] {q['id']}: {err_msg}")
        try:
            durations.append((dt if ok else q["est_min"], q["est_min"]))
            status[q["id"]].update({
                "state": "done" if ok else "failed",
                "minutes": round(dt, 1),
                "returncode": rc,
                "error": None if ok else err_msg if not ok else None,
                "end": datetime.now().isoformat(timespec="seconds"),
                "log": os.path.relpath(log_path, ROOT),
            })
            # 用最近三次「实测 / 预估」的比值修正剩余实验的预估
            recent = durations[-3:]
            scale = sum(a for a, _ in recent) / max(sum(e for _, e in recent), 1e-6)
            remain_min = sum(x["est_min"] for x in Q[i:]) * scale
            eta = datetime.now() + timedelta(minutes=remain_min)
            status["_summary"] = {
                "elapsed": fmt(time.time() - t_start_all),
                "remaining_est_min": round(remain_min, 1),
                "eta": eta.strftime("%Y-%m-%d %H:%M"),
                "scale": round(scale, 2),
            }
            save_status(status)
            s = status.get("_summary", {})
            print(f"      完成状态：{'成功' if ok else '失败 rc=' + str(rc)} "
                  f"| 用时 {dt:.1f} min | 已完成 {i}/{len(Q)} "
                  f"| 剩余预估 {s['remaining_est_min']} min，ETA {s['eta']}")
        except Exception as e:      # 状态记录异常不应中断整队
            print(f"      [警告] 状态记录异常（不影响后续实验）：{e}")

    print("\n[All done] 队列执行结束，累计", fmt(time.time() - t_start_all))
    save_status(status)

    # ---------- 执行结果汇总 ----------
    st = load_status()
    ok_l, fail_l, skip_l = [], [], []
    for q in Q:
        s = st.get(q["id"], {})
        state = s.get("state", "skipped")
        if state == "done":
            ok_l.append((q, s))
        elif state == "failed":
            fail_l.append((q, s))
        else:
            skip_l.append((q, s))
    print("\n" + "=" * 78)
    print("执行结果汇总")
    print("=" * 78)
    print(f"  成功 {len(ok_l)} 个 | 失败 {len(fail_l)} 个 | 跳过 {len(skip_l)} 个"
          f" | 合计 {len(Q)} 个")
    if ok_l:
        print(f"\n  [成功] {len(ok_l)} 个：")
        for q, s in ok_l:
            rp = os.path.join(OUT, q["out"], "result.json")
            miou = ""
            try:
                with open(rp, encoding="utf-8") as f:
                    d = json.load(f)
                t = d.get("test") or {}
                v = d.get("val") or {}
                miou = f"test mIoU={t.get('mIoU', v.get('mIoU', 0)):.2f}"
            except Exception:
                miou = "（无指标）"
            print(f"    - {q['id']:<24s} {q['name']:<34s} "
                  f"{s.get('minutes', 0):>6.1f} min  {miou}")
    if fail_l:
        print(f"\n  [失败] {len(fail_l)} 个：")
        for q, s in fail_l:
            print(f"    - {q['id']:<24s} {q['name']:<34s} "
                  f"rc={s.get('returncode')} {str(s.get('error', ''))[:80]}")
            print(f"        日志：{s.get('log', '')}")
    if skip_l:
        print(f"\n  [跳过] {len(skip_l)} 个：")
        for q, s in skip_l:
            print(f"    - {q['id']:<24s} {q['name']:<34s} （本轮未执行）")
    print("=" * 78)


if __name__ == "__main__":
    main()
