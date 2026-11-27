# -*- coding: utf-8 -*-
"""
把 DP-SAM 的三个缺陷数据集转换为 SAMamba 要求的目录结构。

SAMamba (basicseg/data/load_data.py) 的数据契约与我们的约定有三处致命差异，
本脚本逐条消除：

差异 1 —— 文件名必须**含扩展名完全一致**
    load_data.py 里靠字符串替换定位 mask：
        mask_path = image_path.replace(self.image_root, self.mask_root)
    我们是 images/*.jpg + masks/*.png，替换后仍指向 .jpg，直接读空。
    → 统一输出为 .png（images 转 png，masks 保持 png）。

差异 2 —— mask 值域必须是 {0, 255}
    load_data.py 里 mask = np.array(cv2.imread(..., IMREAD_GRAYSCALE)) / 255.
    我们的 mask 是**多类语义标签**（NEU-Seg 0-3，MT 0-5，GC10 0-10）。
    若原样拷贝，标签 1 会变成 1/255 ≈ 0.004，训练直接崩塌。
    → 二值崩塌：所有 >0 的类别合并为 255。

差异 3 —— 划分是 trainval / test 两级，不是 train / val / test 三级
    → train.txt + val.txt 合并写入 trainval/，test.txt 写入 test/。

另外 SAMamba 的 head 是单通道二值输出，无法表达多类缺陷；
因此迁移到我们的数据必然是"缺陷 vs 背景"的二值任务，
与 DP-SAM 的多类 mIoU **口径不可直接比较**，比较时须用二值崩塌后的同一口径。

用法：
    python tools/convert_to_samamba.py --dry-run                 # 只体检，不写盘
    python tools/convert_to_samamba.py --datasets NEU-Seg        # 只转一个
    python tools/convert_to_samamba.py --verify-only             # 只校验已生成的目录
"""
import argparse
import os
import shutil
import sys
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATASETS = ["NEU-Seg", "Magnetic-Tile", "GC10-DET"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _read_split(root, name):
    """读取 ImageSets/Segmentation/{name}.txt，返回 stem 列表。"""
    path = os.path.join(root, "ImageSets", "Segmentation", f"{name}.txt")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def _index(root):
    """建立 stem -> 完整路径 的索引（images 与 masks 分别建）。"""
    idx = {}
    for sub in ("images", "masks"):
        d = os.path.join(root, sub)
        m = {}
        if os.path.isdir(d):
            for fn in os.listdir(d):
                stem, ext = os.path.splitext(fn)
                if ext.lower() in IMG_EXTS:
                    m[stem] = os.path.join(d, fn)
        idx[sub] = m
    return idx


def _to_binary_mask(arr):
    """多类语义标签 -> {0,255} 二值。"""
    return ((arr > 0).astype(np.uint8)) * 255


def convert_one(src_root, dst_root, dry_run=False, image_ext=".png"):
    """转换单个数据集，返回统计字典。"""
    idx = _index(src_root)
    imgs, msks = idx["images"], idx["masks"]
    stem_all = sorted(set(imgs) & set(msks))
    missing_img = sorted(set(msks) - set(imgs))
    missing_msk = sorted(set(imgs) - set(msks))

    stat = {
        "dataset": os.path.basename(src_root.rstrip("/\\")),
        "n_paired": len(stem_all),
        "missing_image": len(missing_img),
        "missing_mask": len(missing_msk),
        "groups": {},
        "label_values": Counter(),
        "src_bytes": 0,
        "dst_bytes": 0,
        "warnings": [],
    }
    if missing_img:
        stat["warnings"].append(f"{len(missing_img)} 个 mask 无对应图像，例：{missing_img[:3]}")
    if missing_msk:
        stat["warnings"].append(f"{len(missing_msk)} 张图像无对应 mask，例：{missing_msk[:3]}")

    # 采样统计原始标签取值。
    # 必须**均匀跨步**采样：按文件名排序取前 N 张会落在同一缺陷类别区块里，
    # 实测会只看到 {0,1} 而漏掉 2..10，得出"数据是二值的"错误结论。
    n_sample = min(200, len(stem_all))
    if n_sample:
        step = max(1, len(stem_all) // n_sample)
        for s in stem_all[::step][:n_sample]:
            a = np.array(Image.open(msks[s]))
            stat["label_values"].update({int(v): 1 for v in np.unique(a).tolist()})

    # train+val -> trainval, test -> test
    groups = {}
    tr = _read_split(src_root, "train")
    va = _read_split(src_root, "val")
    te = _read_split(src_root, "test")
    if te is None:
        raise RuntimeError(f"{src_root} 缺少 test.txt")
    if tr is None:
        # 无划分文件时全部进 trainval，test 为空——显式报错更安全
        raise RuntimeError(f"{src_root} 缺少 train.txt")
    groups["trainval"] = list(tr or []) + list(va or [])
    groups["test"] = list(te)

    for gname, stems in groups.items():
        keep = [s for s in stems if s in imgs and s in msks]
        dropped = len(stems) - len(keep)
        stat["groups"][gname] = {"n": len(keep), "dropped": dropped}
        if dropped:
            stat["warnings"].append(f"{gname}: {dropped} 个 stem 在 images/masks 中找不齐，已跳过")
        stat["src_bytes"] += sum(os.path.getsize(imgs[s]) + os.path.getsize(msks[s])
                                 for s in keep)
        if dry_run:
            # 真转一小批到临时目录测体积再外推：png 体积与 jpg 不成固定比例，
            # 用源体积外推会严重低估（实测 GC10 的 png 是 jpg 的 3~6 倍）。
            import tempfile
            n_probe = min(8, len(keep))
            with tempfile.TemporaryDirectory() as td:
                pb = 0
                for s in keep[:n_probe]:
                    pi = os.path.join(td, s + image_ext)
                    pm = os.path.join(td, s + ".m" + image_ext)
                    Image.open(imgs[s]).convert("RGB").save(pi)
                    Image.fromarray(_to_binary_mask(np.array(Image.open(msks[s]))),
                                    mode="L").save(pm)
                    pb += os.path.getsize(pi) + os.path.getsize(pm)
                stat["dst_bytes"] += int(pb / n_probe * len(keep))
            continue

        gi = os.path.join(dst_root, gname, "images")
        gm = os.path.join(dst_root, gname, "masks")
        os.makedirs(gi, exist_ok=True)
        os.makedirs(gm, exist_ok=True)
        for s in keep:
            ip, mp = imgs[s], msks[s]
            stat["src_bytes"] += os.path.getsize(ip) + os.path.getsize(mp)
            out_i = os.path.join(gi, s + image_ext)
            # 图像：统一扩展名（jpg -> png 以满足契约 1）；已是目标格式则直接拷贝
            if os.path.abspath(ip) == os.path.abspath(out_i):
                shutil.copy2(ip, out_i)
            else:
                Image.open(ip).convert("RGB").save(out_i)
            # mask：多类 -> 二值 {0,255}
            arr = np.array(Image.open(mp))
            Image.fromarray(_to_binary_mask(arr), mode="L").save(os.path.join(gm, s + image_ext))
            stat["dst_bytes"] += (os.path.getsize(out_i)
                                  + os.path.getsize(os.path.join(gm, s + image_ext)))
    return stat


def verify_one(dst_root, image_ext=".png"):
    """校验已生成目录是否满足 SAMamba 的三条契约。返回 (ok, 消息列表)。"""
    msgs, ok = [], True
    for g in ("trainval", "test"):
        gi = os.path.join(dst_root, g, "images")
        gm = os.path.join(dst_root, g, "masks")
        if not os.path.isdir(gi):
            msgs.append(f"[{g}] 缺少 images 目录")
            ok = False
            continue
        fi = sorted(os.listdir(gi))
        fm = sorted(os.listdir(gm)) if os.path.isdir(gm) else []
        if fi != fm:  # 契约 1：文件名含扩展名严格一致
            d = set(fi) ^ set(fm)
            msgs.append(f"[{g}] 文件名不一致（{len(d)} 个），例：{sorted(d)[:3]}")
            ok = False
        msgs.append(f"[{g}] images={len(fi)} masks={len(fm)}")
        # 契约 2：mask 值域 ⊆ {0,255}
        bad = []
        for fn in fm[:300]:
            v = set(np.unique(np.array(Image.open(os.path.join(gm, fn)))).tolist())
            if not v <= {0, 255}:
                bad.append((fn, sorted(v)))
        if bad:
            msgs.append(f"[{g}] mask 值域越界 {len(bad)} 个，例：{bad[:2]}")
            ok = False
        else:
            msgs.append(f"[{g}] mask 值域 ⊆ {{0,255}} ✓（抽查 {min(len(fm),300)} 张）")
    return ok, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data", help="DP-SAM 数据根目录（含各数据集子目录）")
    ap.add_argument("--out-root", default="data_samamba", help="输出根目录")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--image-ext", default=".png", choices=[".png", ".jpg"])
    ap.add_argument("--dry-run", action="store_true", help="只体检与估算体积，不写盘")
    ap.add_argument("--verify-only", action="store_true", help="只校验已生成目录")
    args = ap.parse_args()

    if args.verify_only:
        allok = True
        for ds in args.datasets:
            ok, msgs = verify_one(os.path.join(args.out_root, ds), args.image_ext)
            print(f"\n=== {ds} ===")
            for m in msgs:
                print("   ", m)
            allok &= ok
        print("\n总校验：", "通过" if allok else "未通过")
        return 0 if allok else 1

    print(f"{'dataset':14s} {'paired':>7s} {'trainval':>9s} {'test':>6s} "
          f"{'标签值':>16s} {'源体积':>9s} {'输出体积':>9s}")
    total = 0
    for ds in args.datasets:
        src = os.path.join(args.data_root, ds)
        dst = os.path.join(args.out_root, ds)
        if not os.path.isdir(src):
            print(f"{ds:14s} 跳过（{src} 不存在）")
            continue
        st = convert_one(src, dst, dry_run=args.dry_run, image_ext=args.image_ext)
        tv = st["groups"].get("trainval", {}).get("n", 0)
        te = st["groups"].get("test", {}).get("n", 0)
        labs = ",".join(str(v) for v in sorted(st["label_values"]))
        print(f"{st['dataset']:14s} {st['n_paired']:7d} {tv:9d} {te:6d} "
              f"{labs:>16s} {st['src_bytes']/1e6:8.1f}M {st['dst_bytes']/1e6:8.1f}M")
        for w in st["warnings"]:
            print(f"    ⚠ {w}")
        total += st["dst_bytes"]

    if args.dry_run:
        print(f"\n[dry-run] 未写盘。输出体积粗估 ≈ {total/1e6:.0f} MB（按前 10 张外推，仅供参考）")
        return 0

    print(f"\n转换完成，输出体积合计 {total/1e6:.1f} MB")
    print("开始校验三条契约……")
    allok = True
    for ds in args.datasets:
        dst = os.path.join(args.out_root, ds)
        if not os.path.isdir(dst):
            continue
        ok, msgs = verify_one(dst, args.image_ext)
        print(f"\n=== {ds} ===")
        for m in msgs:
            print("   ", m)
        allok &= ok
    print("\n总校验：", "通过" if allok else "未通过")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
