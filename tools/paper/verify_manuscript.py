# -*- coding: utf-8 -*-
"""
论文全文数字自查（一致性校验）
=============================================================================
把 `论文正文_DP-SAM.md` 中每个表格的数值抽出来，与 result.json / summary.json
的机器产出逐项比对，输出差异清单。用于交付前的交叉核对，防止转录误差。

用法：
    python tools/paper/verify_manuscript.py --md ../../论文正文_DP-SAM.md
"""

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "paper")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rows_of_md_table(md, caption):
    """抓取某个 **Table X.** 标题之后的 markdown 表格，返回二维 list。"""
    i = md.find(caption)
    if i < 0:
        return None, f"未找到表格标题：{caption}"
    seg = md[i:]
    lines = seg.split("\n")
    start = None
    for j, ln in enumerate(lines[1:40], start=1):
        if ln.strip().startswith("|"):
            start = j
            break
    if start is None:
        return None, f"{caption} 后未找到表格体"
    rows = []
    for ln in lines[start:]:
        if not ln.strip().startswith("|"):
            break
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    # 去掉分隔行
    rows = [r for r in rows if not set("".join(r)) <= set("-: ")]
    return rows, None


def num(cell):
    cell = cell.replace("**", "").replace("*", "").strip()
    m = re.match(r"^-?\d+(\.\d+)?$", cell)
    return float(cell) if m else None


def find_table(md, caption, issues):
    """取表格并做防护：找不到或只有表头时直接记为失败，避免静默跳过。"""
    rows, err = rows_of_md_table(md, caption)
    if err or not rows or len(rows) < 2:
        msg = f"!!! {caption} 未取到有效表格（{err or '行数不足'}）——该节校验未执行"
        print(msg)
        issues.append(msg)
        return []
    return rows


def check_row(name, got, want, tol=0.02, issues=None, log=None):
    ok = got is not None and want is not None and abs(got - want) <= tol
    line = f"   {name:<28s} 正文={got!s:<9s} 源={round(want,4)!s:<10s} {'OK' if ok else '*** 不一致 ***'}"
    print(line)
    if not ok and issues is not None:
        issues.append(line)
    return ok


def main():
    ap = argparse.ArgumentParser("论文数字自查")
    ap.add_argument("--md", default=os.path.join(ROOT, "..", "论文正文_DP-SAM.md"))
    a = ap.parse_args()
    md = open(a.md, encoding="utf-8").read()

    issues = []

    # ---------------- Table 4 主对比 ----------------
    print("\n=== Table 6 主对比（源：E2_baseline/*/result.json 的 test 段）===")
    rows = find_table(md, "**Table 6.**", issues)
    if rows:
        tmap = {
            "DeepLabV3 (ResNet-50)": "deeplabv3_r50",
            "LR-ASPP (MobileNetV3)": "lraspp_mbv3",
            "SegFormer-B0": "segformer_b0",
            "FCN-8s (ResNet-50)": "fcn_r50",
            "DeepLabV3 (MobileNetV3)": "deeplabv3_mbv3",
            "U-Net": "unet",
            "DP-SAM (this work)": "dpsam",
        }
        for r in rows:
            key = r[0].replace("**", "").replace("*", "")
            if key not in tmap:
                continue
            src = load(os.path.join(OUT, "E2_baseline", tmap[key], "result.json"))
            print(f"-- {key}")
            check_row("trainable_M", num(r[1]), src["trainable_M"], 0.02, issues)
            for k, col in [("mIoU", 2), ("Dice", 3), ("mPA", 4), ("BIoU", 5), ("HD95", 6)]:
                check_row(k, num(r[col]), src["test"][k], 0.02, issues)

    # ---------------- Table 4b 分类别 ----------------
    print("\n=== Table 6(b) 分类别 IoU ===")
    rows = find_table(md, "**Table 6(b).**", issues)
    if rows:
        for r in rows:
            key = r[0].replace("**", "").replace("*", "")
            if key not in tmap:
                continue
            src = load(os.path.join(OUT, "E2_baseline", tmap[key], "result.json"))
            pc = src["test"]["per_class_IoU"]
            vals = [num(c) for c in r[1:5]]
            ok = all(v is not None and abs(v - p) <= 0.02 for v, p in zip(vals, pc))
            line = f"   {key:<28s} 正文={vals} 源={[round(p,2) for p in pc]} {'OK' if ok else '*** 不一致 ***'}"
            print(line)
            if not ok:
                issues.append(line)

    # ---------------- Table 6 消融 ----------------
    print("\n=== Table 4 组件消融（源：E4_ablation/*/result.json）===")
    rows = find_table(md, "**Table 4.**", issues)
    if rows:
        seen = {}
        for r in rows:
            cfg = r[0].replace("**", "").strip()
            if cfg not in list("ABCDEFG"):
                continue
            src = load(os.path.join(OUT, "E4_ablation", cfg, "result.json"))
            check_row(f"config {cfg} mIoU", num(r[2]), src["test"]["mIoU"], 0.02, issues)
            check_row(f"config {cfg} trainable", num(r[4]), src["trainable_M"], 0.02, issues)
            if cfg == "G":
                # leave-one-out 行的 Δ 是「相对 F」而非相对上一行
                f = load(os.path.join(OUT, "E4_ablation", "F", "result.json"))
                got = num(r[3].replace("**", "").replace("+", "")
                          .replace("\u2212", "-").split("vs")[0])
                check_row("config G Δ vs F", got,
                          src["test"]["mIoU"] - f["test"]["mIoU"], 0.05, issues)
                continue
            seen[cfg] = src["test"]["mIoU"]
            if cfg != "A":
                prev = seen[chr(ord(cfg) - 1)]
                delta = src["test"]["mIoU"] - prev
                got = num(r[3].replace("**", "").replace("+", "").replace("\u2212", "-"))
                check_row(f"config {cfg} Δ", got, delta, 0.05, issues)

    # ---------------- Table 7 LoRA ----------------
    print("\n=== Table 5 LoRA 配置（源：E5_lora/*/result.json）===")
    rows = find_table(md, "**Table 5.**", issues)
    if rows:
        for r in rows:
            cfg = r[0].replace("**", "").strip()
            if cfg not in ("L3", "L4", "L5"):
                continue
            src = load(os.path.join(OUT, "E5_lora", cfg, "result.json"))
            check_row(f"{cfg} mIoU", num(r[3]), src["test"]["mIoU"], 0.02, issues)
            check_row(f"{cfg} trainable", num(r[4]), src["trainable_M"], 0.02, issues)

    # ---------------- Table 5 跨数据集 ----------------
    print("\n=== Table 8 跨数据集（源：E3_transfer/*/result.json + E2）===")
    rows = find_table(md, "**Table 8.**", issues)
    if rows:
        dsmap = {"NEU-Seg": ("E2_baseline", None),
                 "Magnetic-Tile": ("E3_transfer", "mt_"),
                 "GC10-DET": ("E3_transfer", "gc10_")}
        for r in rows:
            ds, nc, mname = r[0].strip(), r[1].strip(), r[2].replace("**", "").strip()
            if mname.startswith("DeepLabV3 (R50)"):
                sub = dsmap[ds][1] + "deeplabv3_r50" if dsmap[ds][1] else "deeplabv3_r50"
            elif mname.startswith("DP-SAM"):
                sub = dsmap[ds][1] + "dpsam" if dsmap[ds][1] else "dpsam"
            else:
                continue
            src = load(os.path.join(OUT, dsmap[ds][0], sub, "result.json"))
            print(f"-- {ds} / {mname}")
            check_row("mIoU", num(r[3]), src["test"]["mIoU"], 0.02, issues)
            check_row("Dice", num(r[4]), src["test"]["Dice"], 0.02, issues)
            check_row("HD95", num(r[5]), src["test"]["HD95"], 0.05, issues)

    # ---------------- Table 8 标注效率 ----------------
    print("\n=== Table 7 标注效率（源：E7_label_efficient/summary.json）===")
    rows = find_table(md, "**Table 7.**", issues)
    if rows:
        src = load(os.path.join(OUT, "E7_label_efficient", "summary.json"))["rows"]
        for r in rows:
            ratio = r[0].strip()
            if ratio not in ("5%", "10%", "25%", "50%", "100%"):
                continue
            key = {"5%": "0.05", "10%": "0.1", "25%": "0.25", "50%": "0.5", "100%": "1.0"}[ratio]
            for col, mname in [(1, "dpsam"), (2, "unet"), (3, "segformer_b0"), (4, "deeplabv3_r50")]:
                want = src[mname].get(key)
                if key == "1.0":
                    want = load(os.path.join(OUT, "E2_baseline", mname, "result.json"))["test"]["mIoU"]
                check_row(f"{ratio} {mname}", num(r[col]), want, 0.02, issues)

    # ---------------- Table 9 种子 ----------------
    print("\n=== Table 9 种子稳健性 ===")
    rows = find_table(md, "**Table 9.**", issues)
    if rows:
        seeds_src = {42: ("E2_baseline", "dpsam", "deeplabv3_r50"),
                     123: ("E6_seed", "dpsam_s123", "deeplabv3_r50_s123")}
        for r in rows:
            s = r[0].replace("**", "").strip()
            if s not in ("42", "123"):
                continue
            folder, dpsub, dlsub = seeds_src[int(s)]
            dp = load(os.path.join(OUT, folder, dpsub, "result.json"))["test"]["mIoU"]
            dl = load(os.path.join(OUT, folder, dlsub, "result.json"))["test"]["mIoU"]
            check_row(f"seed {s} DP-SAM", num(r[1]), dp, 0.02, issues)
            check_row(f"seed {s} DeepLabV3", num(r[2]), dl, 0.02, issues)

    # ---------------- 结论 ----------------
    print("\n" + "=" * 72)
    if issues:
        print(f"发现 {len(issues)} 处不一致：")
        for x in issues:
            print("  " + x)
        sys.exit(1)
    print("全部数值与实验源文件一致（容差 ±0.02）")


if __name__ == "__main__":
    main()
