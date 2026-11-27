# -*- coding: utf-8 -*-
"""
受控对照实验驱动器 v2
=============================================================================

为什么需要它
-----------------------------------------------------------------------------
2026-10-14 的事故，两次：

    ① 手工拼命令行跑 X1（SoftIoU λ=1.0）时只显式写了损失函数，其余落回默认值。
       而 E2 基线并非默认配置，结果一次改动引入 7 个混淆变量（lora.r_max
       16→32、data.rot_degree 15→30、brightness 0.2→0.3、num_workers 0→4 …），
       LoRA 容量直接翻倍，模型都不是同一个了，结论作废。

    ② v1 版驱动器改成从参考实验的 overrides 重建，但仍用 tools/train.py 入口，
       结果 overrides 大面积失效：SAM 权重没加载（编码器随机初始化）、
       lr/epochs/image_size 全错。根因是 **E2 并非用 tools/train.py 跑的**，
       而是 tools/paper/run_generic.py；run_config.json 只落盘了 overrides，
       真正决定 lr/epochs/image_size/AMP 的 args 没被复原。

v2 的做法
-----------------------------------------------------------------------------
直接调用与参考实验相同的入口 tools/paper/run_generic.py，并把 run_config.json
里的 args 逐项复原，只通过 --overrides 传入本次要偏移的键。
由于 build_cfg() 的默认 overrides 表是确定性的，两边会产生完全相同的基准配置。

用法
-----------------------------------------------------------------------------
    python tools/run_controlled.py \
        --ref outputs/paper/E2_baseline/dpsam/run_config.json \
        --set loss.lam_softiou=0.5 \
        --out outputs/paper/C_softiou0.5

    python tools/run_controlled.py \
        --ref outputs/paper/E2_baseline/dpsam/run_config.json \
        --set train.seed=0 --out outputs/paper/E2_seed0

产出
-----------------------------------------------------------------------------
    <out>/_controlled_diff.json   本次相对参考实验偏移了哪些键（审计用）
    <out>/run_config.json         入口脚本自己落盘的完整配置
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENTRY = os.path.join(HERE, "paper", "run_generic.py")

# run_generic.py 中 store_true 形式的开关，需按布尔值决定是否加 flag
FLAG_ARGS = ["no_pretrained", "smoke", "eval_only", "tta", "no_test_eval", "no_amp"]
# 直接以字符串/数值形式传递的参数
VALUE_ARGS = ["model", "variant", "dataset", "epochs", "batch_size",
              "image_size", "lr", "seed", "split", "ckpt"]

# 命令行 args 与配置项的同义键联动。
# 例：--set train.epochs=48 时，若只走 --overrides，config 里确实是 48 轮，
# 但入口脚本记录的 args.epochs 仍是参考实验的 24，result.json / run_config.json
# 的 epochs 字段会与实际训练轮数不符（E48 实验正是踩到这点）。
# 这里让 override 同时改写命令行参数，保证落盘元数据与实际训练一致。
ARG_FROM_OV = {"train.epochs": "epochs", "train.batch_size": "batch_size",
               "train.lr": "lr", "train.seed": "seed"}


def parse_kv(pairs):
    out = {}
    for s in pairs:
        if "=" not in s:
            raise SystemExit(f"[controlled] --set 格式应为 key=value，收到：{s}")
        k, v = s.split("=", 1)
        out[k] = v
    return out


def build_cmd(ref_args, override, out_dir):
    cmd = [sys.executable, ENTRY]
    eff = dict(ref_args)
    for ov_key, arg_key in ARG_FROM_OV.items():
        if ov_key in override:
            eff[arg_key] = override[ov_key]
    for k in VALUE_ARGS:
        v = eff.get(k, None)
        if v is None:
            continue
        if isinstance(v, bool):     # 理论上不会，防御
            continue
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    cmd += ["--out", out_dir]
    for f in FLAG_ARGS:
        if ref_args.get(f, False):
            cmd.append(f"--{f.replace('_', '-')}")
    if override:
        # 注意：--overrides 是逗号分隔的 k=v，
        # 因此值里不能含逗号（如 lora.target_modules=('q','v') 无法这样传）。
        bad = [k for k, v in override.items() if "," in str(v)]
        if bad:
            raise SystemExit(f"[controlled] --overrides 不支持含逗号的值，违规键：{bad}。"
                             f"请直接改 run_generic.py 的默认表。")
        cmd += ["--overrides", ",".join(f"{k}={v}" for k, v in override.items())]
    return cmd


def main():
    p = argparse.ArgumentParser("受控对照实验驱动 v2")
    p.add_argument("--ref", required=True, help="参考实验的 run_config.json")
    p.add_argument("--set", nargs="*", default=[], help="要偏移的键，如 loss.lam_softiou=0.5")
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--diff-only", action="store_true", help="只打印命令行，不训练")
    a = p.parse_args()

    rc = json.load(open(a.ref, encoding="utf-8"))
    ref_args = dict(rc.get("args") or {})
    ref_ov = dict(rc.get("overrides") or {})
    delta = parse_kv(a.set)

    # 参考实验自带的 --overrides 必须一并复原。
    # build_cfg() 的默认表对"模型身份"是中立的：SAM-Full 之所以是 SAM-Full，
    # 靠的是参考实验命令行上的 train.train_encoder=true / lora.enabled=false /
    # train.train_lora=false / train.lr_backbone_scale=0.2。v2 只复原 args 而
    # 丢掉 args.overrides，这四项会静默退回默认，跑出来的是冻结编码器的 DP-SAM，
    # 模型都不是同一个——与 2026-10-14 的 X1 事故同源。这里把它们并回 override。
    ref_user_ov = dict(ref_args.get("overrides") or {})
    override = dict(ref_user_ov)
    override.update(delta)

    cmd = build_cmd(ref_args, override, a.out)

    print("=" * 78)
    print("受控对照检查（v2.1）")
    print("=" * 78)
    print(f"参考实验   : {a.ref}")
    print(f"入口脚本   : tools/paper/run_generic.py")
    print(f"基准 overrides: {len(ref_ov)} 项（由 build_cfg 默认表产生，两边一致）")
    if ref_user_ov:
        print(f"参考实验自带 overrides: {len(ref_user_ov)} 项（已强制复原，否则模型身份会变）")
        for k, v in ref_user_ov.items():
            print(f"    {k} = {v!r}")
    print(f"本次要偏移 : {len(delta)} 项（相对参考实验的已解析配置）")
    for k, v in delta.items():
        print(f"    {k}: {ref_ov.get(k, '(默认)')!r}  →  {v!r}")
    if not delta:
        print("    （无偏移，即原样复现参考实验——用于估 seed 噪声）")
    print()
    eff = dict(ref_args)
    for ov_key, arg_key in ARG_FROM_OV.items():
        if ov_key in override:
            eff[arg_key] = override[ov_key]
    changed_args = [ARG_FROM_OV[o] for o in delta if o in ARG_FROM_OV]
    print("复原的关键 args：")
    for k in VALUE_ARGS + FLAG_ARGS:
        if k in eff:
            mark = "  <<< 被覆盖" if k in changed_args else ""
            print(f"    {k:16s} = {eff[k]!r}{mark}")
    print()
    print("命令行：")
    print("  " + " ".join(cmd[1:]))
    print("=" * 78)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "_controlled_diff.json"), "w", encoding="utf-8") as f:
        json.dump({"ref": a.ref, "delta": delta, "ref_user_overrides": ref_user_ov,
                   "override": override,
                   "ref_args": ref_args, "effective_args": eff, "cmd": cmd},
                  f, ensure_ascii=False, indent=2)

    if a.diff_only:
        print("[diff-only] 未启动训练")
        return

    env = dict(os.environ)
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env["PYTHONUNBUFFERED"] = "1"
    r = subprocess.call(cmd, cwd=ROOT, env=env)
    sys.exit(r)


if __name__ == "__main__":
    main()
