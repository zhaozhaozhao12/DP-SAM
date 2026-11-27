"""Render every LaTeX fragment in the manuscript to PNG for Word typesetting.

Run with the pytorch_2.4_gpu interpreter (matplotlib + PIL available):
    python tools/paper/render_math.py

Produces outputs/paper/formulas/*.png and outputs/paper/formulas/manifest.json
"""
import hashlib
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MD = os.path.join(ROOT, "..", "论文正文_DP-SAM.md")
OUT = os.path.join(ROOT, "outputs", "paper", "formulas")
os.makedirs(OUT, exist_ok=True)


def strip_tag(latex):
    """Remove \\tag{N} and return (latex_without_tag, tag_string)."""
    m = re.search(r"\\tag\{([^}]*)\}", latex)
    tag = m.group(1) if m else None
    latex = re.sub(r"\s*\\tag\{[^}]*\}\s*", "", latex)
    return latex.strip(), tag


def render(latex, name, fontsize, dpi=300):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.patch.set_alpha(0.0)
    fig.text(0.0, 0.5, f"${latex}$", fontsize=fontsize)
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=dpi, transparent=True, bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    with Image.open(path) as im:
        w, h = im.size
    return path, w, h


def main():
    md = open(MD, encoding="utf-8").read()
    body = md.split("## References")[0]

    manifest = {"block": [], "inline": {}}

    # ---- block equations: $$ ... $$ (own line) ----
    blocks = []
    for m in re.finditer(r"^\$\$(.+?)\$\$\s*$", body, re.M):
        latex, tag = strip_tag(m.group(1))
        blocks.append((m.group(0), latex, tag))
    print(f"block equations: {len(blocks)}")

    for i, (raw, latex, tag) in enumerate(blocks):
        path, w, h = render(latex, f"block_{i:02d}", 13)
        manifest["block"].append({"raw": raw, "latex": latex, "tag": tag,
                                  "file": path, "w": w, "h": h, "dpi": 300})

    # ---- inline equations: $ ... $ ----
    residual = body
    for raw, _, _ in blocks:
        residual = residual.replace(raw, "")
    inlines = re.findall(r"\$([^$\n]+?)\$", residual)
    uniq = []
    for s in inlines:
        if s not in uniq:
            uniq.append(s)
    print(f"inline equations: {len(inlines)} total, {len(uniq)} unique")

    for s in uniq:
        key = hashlib.md5(s.encode("utf-8")).hexdigest()[:12]
        path, w, h = render(s, f"inline_{key}", 16, dpi=400)
        manifest["inline"][s] = {"file": path, "w": w, "h": h, "dpi": 400}

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("written:", os.path.join(OUT, "manifest.json"))


if __name__ == "__main__":
    main()
