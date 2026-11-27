"""核验 Table 2：测试集前景像素占比、图像原生分辨率。

纯读取、只读iamge + mask，不做任何训练。
输出 JSON 到 outputs/paper/_tab2_foreground.json
"""
import os
import json
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "outputs", "paper", "_tab2_foreground.json")

DATASETS = ["NEU-Seg", "GC10-DET", "Magnetic-Tile"]

report = {}

for ds in DATASETS:
    base = os.path.join(ROOT, "data", ds)
    sets = os.path.join(base, "ImageSets", "Segmentation")
    names = [l.strip() for l in open(os.path.join(sets, "test.txt")) if l.strip()]
    img_dir = os.path.join(base, "images")
    msk_dir = os.path.join(base, "masks")

    fg = 0
    tot = 0
    sizes = {}
    max_label = 0
    for n in names:
        stem = os.path.splitext(os.path.basename(n))[0]
        ip = None
        for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            for cand in (os.path.join(img_dir, stem + ext),
                         os.path.join(img_dir, n)):
                if os.path.exists(cand):
                    ip = cand
                    break
            if ip:
                break
        mp = None
        for ext in (".png", ".jpg", ".bmp", ".tif", ".tiff"):
            for cand in (os.path.join(msk_dir, stem + ext),
                         os.path.join(msk_dir, n)):
                if os.path.exists(cand):
                    mp = cand
                    break
            if mp:
                break
        if ip is None or mp is None:
            print(f"[WARN] {ds}: missing files for {n} img={ip} mask={mp}")
            continue
        im = Image.open(ip)
        sizes[im.size] = sizes.get(im.size, 0) + 1
        m = np.array(Image.open(mp))
        if m.ndim == 3:
            m = m[..., 0]
        max_label = max(max_label, int(m.max()))
        fg += int((m > 0).sum())
        tot += m.size

    report[ds] = {
        "n_images": len(names),
        "foreground_pct": round(100.0 * fg / tot, 2),
        "background_pct": round(100.0 * (tot - fg) / tot, 2),
        "native_sizes_top": sorted(sizes.items(), key=lambda kv: -kv[1])[:4],
        "mask_max_value": max_label,
    }
    print(ds, report[ds])

with open(OUT, "w") as f:
    json.dump(report, f, indent=2)
print("saved ->", OUT)
