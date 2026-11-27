# -*- coding: utf-8 -*-
"""
X1（SoftIoU 强度扫描）结果汇总。

判据（方案 4.3，事先写死）：
    主判据  融合后 clean mIoU **严格高于** DP-SAM 基线 75.36 + 1.0 = 76.36
    副判据  HD95 不恶化（基线 46.99；数值越小越好，恶化 = 增大）
    地板效应检查 任何"损失小"的结论必须先查 clean 绝对值

用法：
    python tools/summarize_x1.py                      # 汇总 outputs/paper/X1_softiou*
    python tools/summarize_x1.py --dirs a b c         # 指定目录
"""
import argparse
import glob
import json
import os

BASELINE = {"mIoU": 75.36, "HD95": 46.99}
MARGIN = 1.0


def load(d):
    """从训练输出目录取最佳指标。兼容 result.json / history.json 两种形态。"""
    p = os.path.join(d, "result.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        return r
    # 训练未结束时退回 history.json 的最后一个 epoch
    p = os.path.join(d, "history.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            h = json.load(f)
        rows = h if isinstance(h, list) else h.get("history", [])
        if rows:
            return rows[-1]
    return None


def pick(m, *keys):
    for k in keys:
        if isinstance(m, dict) and k in m and isinstance(m[k], (int, float)):
            return float(m[k])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=None)
    ap.add_argument("--pattern", default="outputs/paper/X1_softiou*")
    args = ap.parse_args()

    dirs = args.dirs or sorted(d for d in glob.glob(args.pattern) if os.path.isdir(d))
    if not dirs:
        print("未找到任何 X1 输出目录")
        return 1

    print(f"基线：mIoU {BASELINE['mIoU']}  HD95 {BASELINE['HD95']}   判据：mIoU > {BASELINE['mIoU'] + MARGIN}")
    print()
    print(f"{'λ':>6} | {'mIoU':>8} {'Δ':>7} | {'HD95':>8} {'Δ':>7} | {'BIoU':>7} | 判定")
    print("-" * 68)

    best = None
    for d in dirs:
        name = os.path.basename(d.rstrip("/\\"))
        lam = name.replace("X1_softiou", "")
        m = load(d)
        if m is None:
            print(f"{lam:>6} | {'（未完成，无 result/history）':>40}")
            continue
        miou = pick(m, "mIoU", "best_miou", "miou")
        hd95 = pick(m, "HD95", "hd95")
        biou = pick(m, "BIoU", "biou")
        if miou is None:
            print(f"{lam:>6} | 指标缺失：{list(m)[:8]}")
            continue
        d_m = miou - BASELINE["mIoU"]
        d_h = (hd95 - BASELINE["HD95"]) if hd95 is not None else float("nan")
        if hd95 is None:
            verdict = "mIoU 达成" if d_m > MARGIN else "未达成"
        elif d_m > MARGIN and d_h <= 0:
            verdict = "**达成**"
        elif d_m > MARGIN:
            verdict = f"mIoU 达成但 HD95 +{d_h:.2f}"
        else:
            verdict = "未达成"
        print(f"{lam:>6} | {miou:8.2f} {d_m:+7.2f} | "
              f"{(f'{hd95:8.2f}' if hd95 is not None else '     n/a')} "
              f"{(f'{d_h:+7.2f}' if hd95 is not None else '     n/a')} | "
              f"{(f'{biou:7.2f}' if biou is not None else '    n/a')} | {verdict}")
        if best is None or (miou > (best[1] or -1)):
            best = (lam, miou, hd95)

    print("-" * 68)
    if best:
        print(f"最佳：λ={best[0]}  mIoU={best[1]:.2f}（Δ {best[1] - BASELINE['mIoU']:+.2f}）")

    # 地板效应检查提醒
    print("\n提醒：若某臂 HD95 缺失或 mIoU < 70，其任何'损失更小'的读数一律判为地板效应，不予采信。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
