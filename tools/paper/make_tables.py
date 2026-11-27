# -*- coding: utf-8 -*-
"""
从各实验的 result.json 汇总论文表格（Table 4 / 5 / 6 / 7 / 8）
=============================================================================
输出 Markdown 表格，可直接粘贴进论文，位于 outputs/paper/tables/。

用法：
    python tools/paper/make_tables.py
"""

import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "paper")
TABLES = os.path.join(OUT, "tables")

MODEL_LABELS = {
    "unet": "U-Net",
    "fcn_r50": "FCN-8s (ResNet-50)",
    "deeplabv3_r50": "DeepLabV3 (ResNet-50)",
    "deeplabv3_mbv3": "DeepLabV3 (MobileNetV3)",
    "lraspp_mbv3": "LR-ASPP (MobileNetV3)",
    "segformer_b0": "SegFormer-B0",
    "dpsam": "DP-SAM（本文）",
}

VARIANT_DESC = {
    "A": "基线：冻结 SAM 编码器 + 原生掩膜解码器 + 网格点提示",
    "B": "+ 输入自适应层 InputAdapter",
    "C": "+ LoRA 适配",
    "D": "+ DPG 动态提示生成",
    "E": "+ MSG-Decoder",
    "F": "+ 边界损失（完整模型）",
    "L3": "W_q+W_v，均匀 r=16",
    "L4": "W_q/k/v/o 四矩阵，均匀 r=16",
    "L5": "W_q+W_v，均匀 r=8",
    "L6": "W_q+W_v，深度递减 16→4（本文）",
}


def load_result(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_row(label, cells):
    return "| " + " | ".join([label] + cells) + " |"


def table_main(rows):
    """主对比表：方法 × mIoU/Dice/mPA/HD95/BIoU + 参数量"""
    head = "| 方法 | 可训练参数 (M) | mIoU (%) | Dice (%) | mPA (%) | BIoU (%) | HD95 |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [head, sep]
    for r in sorted(rows, key=lambda x: -(x.get("test", {}).get("mIoU", -1))):
        t = r.get("test", {})
        tt = r.get("test_tta", {})
        m = r.get("model", "")
        label = MODEL_LABELS.get(m, m)
        if r.get("variant"):
            label += f" ({r['variant']})"
        init_tag = "‡" if r.get("ckpt") else ""
        lines.append(_fmt_row(label + init_tag, [
            f"{r.get('trainable_M', 0):.2f}",
            f"**{t.get('mIoU', 0):.2f}**" if m == "dpsam" else f"{t.get('mIoU', 0):.2f}",
            f"{t.get('Dice', 0):.2f}",
            f"{t.get('mPA', 0):.2f}",
            f"{t.get('BIoU', 0):.2f}",
            f"{t.get('HD95', 0):.2f}",
        ]))
        if tt.get("mIoU"):
            lines.append(_fmt_row(f"　└ {label} + TTA", [
                "—", f"{tt.get('mIoU', 0):.2f}", f"{tt.get('Dice', 0):.2f}",
                f"{tt.get('mPA', 0):.2f}", f"{tt.get('BIoU', 0):.2f}",
                f"{tt.get('HD95', 0):.2f}"]))
    return "\n".join(lines)


def table_perclass(rows, names):
    head = "| 方法 | " + " | ".join(names) + " |"
    sep = "|---|" + "---|" * len(names)
    lines = [head, sep]
    for r in sorted(rows, key=lambda x: -(x.get("test", {}).get("mIoU", -1))):
        m = r.get("model", "")
        label = MODEL_LABELS.get(m, m)
        pc = r.get("test", {}).get("per_class_IoU", []) or []
        cells = [f"{v:.2f}" for v in pc]
        if len(cells) < len(names):
            cells += ["—"] * (len(names) - len(cells))
        lines.append(_fmt_row(label, cells))
    return "\n".join(lines)


def table_ablation(rows, keys, names):
    head = "| 配置 | mIoU (%) | Δ vs 上一行 | 可训练参数 (M) |"
    sep = "|---|---|---|---|"
    lines = [head, sep]
    prev = None
    for k in keys:
        r = next((x for x in rows if x.get("variant") == k), None)
        if r is None:
            lines.append(_fmt_row(f"{k}：{VARIANT_DESC.get(k, '')}", ["—", "—", "—"]))
            continue
        v = r.get("test", {}).get("mIoU", r.get("best_val_mIoU", 0))
        delta = "—" if prev is None else f"{v - prev:+.2f}"
        lines.append(_fmt_row(f"{k}：{VARIANT_DESC.get(k, '')}",
                              [f"{v:.2f}", delta, f"{r.get('trainable_M', 0):.2f}"]))
        prev = v
    return "\n".join(lines)


def table_transfer(rows):
    lines = ["| 数据集 | 方法 | mIoU (%) | Dice (%) | HD95 |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: x.get("dataset", "")):
        m = r.get("model", "")
        t = r.get("test", {})
        lines.append(_fmt_row(f"{r.get('dataset')} / {MODEL_LABELS.get(m, m)}", [
            f"{t.get('mIoU', 0):.2f}", f"{t.get('Dice', 0):.2f}",
            f"{t.get('HD95', 0):.2f}"]))
    return "\n".join(lines)


def main():
    os.makedirs(TABLES, exist_ok=True)
    names = ["背景", "夹杂", "补丁", "划痕"]

    groups = {}
    for rp in glob.glob(os.path.join(OUT, "**", "result.json"), recursive=True):
        try:
            r = load_result(rp)
        except Exception:
            continue
        rel = os.path.relpath(os.path.dirname(rp), OUT).replace("\\", "/")
        groups.setdefault(rel.split("/")[0], []).append(r)

    md = ["# DP-SAM 论文实验数据表（自动生成）",
          "",
          "> 所有数值均为各模型在自己的**最佳验证集权重**下、于**测试集**上计算所得。",
          "> ‡ 表示以多阶段训练获得的最佳权重（见正文训练策略说明）。", ""]

    if "E2_baseline" in groups:
        md += ["## Table 4　NEU-Seg 测试集主对比（同划分 / 同增强 / 同损失 / 同预算）", "",
               table_main(groups["E2_baseline"]), "",
               "### Table 4b　分类别 IoU（%）", "",
               table_perclass(groups["E2_baseline"], names), ""]

    if "E4_ablation" in groups:
        md += ["## Table 6　组件累积消融（逐项累加）", "",
               table_ablation(groups["E4_ablation"], list("ABCDEF"), names), ""]

    if "E5_lora" in groups:
        md += ["## Table 7　LoRA 插入位置与秩配置消融", "",
               table_ablation(groups["E5_lora"], ["L3", "L4", "L5"], names), ""]

    if "E3_transfer" in groups:
        md += ["## Table 5　跨数据集泛化能力", "",
               table_transfer(groups["E3_transfer"]), ""]

    if "E1_final" in groups:
        md += ["## Table 3　本文最终模型（完整训练策略）", "",
               table_main(groups["E1_final"]), ""]

    out_md = os.path.join(TABLES, "all_tables.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[Saved] {out_md}")


if __name__ == "__main__":
    main()
