# -*- coding: utf-8 -*-
"""
A7 结果核对：把 seed 42 与 seed 123 配成对，判断核心断言是否扛得住种子抖动
=============================================================================
论文里每一个"残余差距"都是**两个模型的差值**。只给其中一侧补种子，并不能说明
差值的稳定性。因此本脚本做**配对比较**：同一差值在两个种子下各算一遍，再看
差值本身是否漂移、是否变号。

判据（经验阈值）：
    |残余均值| > 2 × 种子标准差   →  差距稳健，可作为强断言写进论文
    |残余均值| < 2 × 种子标准差   →  与噪声不可分，必须弱化为"方向性"
    两种子下符号相反               →  断言不成立，禁止写入

用法：
    python tools/paper/analyze_a7_seeds.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# (显示名, seed42 路径, seed123 路径)
PAIRS_NEU = [
    ("DP-SAM (LoRA)", "outputs/paper/A3_epoch_budget/dpsam_e24",
     "outputs/paper/A7_seeds/neu_dpsam_e24_s123"),
    ("SAM-Full", "outputs/paper/A1_full_ft/sam_full_bb1e-4_e24",
     "outputs/paper/A7_seeds/neu_samfull_e24_s123"),
    ("DeepLabV3-R50", "outputs/paper/A3_epoch_budget/deeplabv3_r50_e24",
     "outputs/paper/A7_seeds/neu_deeplabv3_r50_e24_s123"),
    ("LR-ASPP-MBV3", "outputs/paper/A3_epoch_budget/lraspp_mbv3_e24",
     "outputs/paper/A7_seeds/neu_lraspp_mbv3_e24_s123"),
]

PAIRS_MT = [
    ("DP-SAM (LoRA)", "outputs/paper/A4_mt_budget/dpsam_e24",
     "outputs/paper/A7_seeds/mt_dpsam_e24_s123"),
    ("SAM-Full", "outputs/paper/A5_mt_lr/samfull_e24_noES",
     "outputs/paper/A7_seeds/mt_samfull_e24_s123"),
    ("LR-ASPP-MBV3", "outputs/paper/A4_mt_budget/lraspp_mbv3_e24",
     "outputs/paper/A7_seeds/mt_lraspp_mbv3_e24_s123"),
]

# 需要检验的差值：(标签, 被减数, 减数)
GAPS_NEU = [
    ("残余 SAM-Full − DeepLabV3", "SAM-Full", "DeepLabV3-R50"),
    ("残余 SAM-Full − LR-ASPP", "SAM-Full", "LR-ASPP-MBV3"),
    ("解冻收益 SAM-Full − DP-SAM", "SAM-Full", "DP-SAM (LoRA)"),
]

GAPS_MT = [
    ("残余 SAM-Full − LR-ASPP", "SAM-Full", "LR-ASPP-MBV3"),
    ("解冻收益 SAM-Full − DP-SAM", "SAM-Full", "DP-SAM (LoRA)"),
]


def load(d):
    p = os.path.join(ROOT, d, "result.json")
    if not os.path.isfile(p):
        return None
    j = json.load(open(p, encoding="utf-8"))
    return j.get("test", {}).get("mIoU", None)


def mean_std(a, b):
    """两点样本：均值 + 无偏标准差（自由度 1）。"""
    if a is None or b is None:
        return None, None
    m = (a + b) / 2.0
    s = abs(a - b) / (2 ** 0.5)
    return m, s


def section(title, pairs, gaps):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    vals = {}
    print(f"{'模型':<18}{'seed42':>9}{'seed123':>10}{'均值±std':>20}{'状态':>10}")
    print("-" * 78)
    for name, p42, p123 in pairs:
        v42, v123 = load(p42), load(p123)
        vals[name] = (v42, v123)
        if v42 is None or v123 is None:
            flag = "缺数据"
            v42s = "-" if v42 is None else f"{v42:.2f}"
            v123s = "-" if v123 is None else f"{v123:.2f}"
            print(f"{name:<18}{v42s:>9}{v123s:>10}{'—':>20}{flag:>10}")
            continue
        m, s = mean_std(v42, v123)
        print(f"{name:<18}{v42:>9.2f}{v123:>10.2f}{m:>14.2f} ±{s:>5.2f}")
    print("-" * 78)

    print(f"\n{'差值断言':<30}{'seed42':>10}{'seed123':>10}{'均值':>10}{'std':>8}{'判定':>12}")
    print("-" * 78)
    for label, a, b in gaps:
        g42 = None if vals.get(a, (None, None))[0] is None or vals.get(b, (None, None))[0] is None \
            else vals[a][0] - vals[b][0]
        g123 = None if vals.get(a, (None, None))[1] is None or vals.get(b, (None, None))[1] is None \
            else vals[a][1] - vals[b][1]
        if g42 is None or g123 is None:
            print(f"{label:<30}{'—':>10}{'—':>10}{'—':>10}{'—':>8}{'缺数据':>12}")
            continue
        m, s = mean_std(g42, g123)
        if g42 * g123 < 0:
            verdict = "变号 ⛔"
        elif abs(m) > 2 * max(s, 1e-9):
            verdict = "稳健 ✅"
        else:
            verdict = "不可分 ⚠"
        print(f"{label:<30}{g42:>10.2f}{g123:>10.2f}{m:>10.2f}{s:>8.2f}{verdict:>12}")
    print("-" * 78)


def main():
    section("NEU-Seg @24 epochs（配对种子稳健性）", PAIRS_NEU, GAPS_NEU)
    section("Magnetic-Tile @24 epochs（配对种子稳健性）", PAIRS_MT, GAPS_MT)

    print("\n【结论口径建议】")
    print("  · 判定为“稳健”的差值：可直接写入论文（正文需同时给出 std）")
    print("  · 判定为“不可分”的差值：绝对值与种子噪声同量级，")
    print("    只能写方向性（如 “remains slightly below”），不得断言具体数值")
    print("  · 判定为“变号”的差值：断言不成立，必须删除或重新设计实验")
    print("\n提示：std 用两点无偏估计 |a−b|/√2（自由度 n−1=1），样本极小，宜向上取整。")


if __name__ == "__main__":
    main()
