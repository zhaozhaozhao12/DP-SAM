"""Aggregate measured train_seconds to build a cost model for planning."""
import glob
import json
import os
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
files = glob.glob(os.path.join(ROOT, "outputs", "paper", "**", "result.json"), recursive=True)

N_IMG = {"NEU-Seg": 3267, "GC10-DET": 1840, "Magnetic-Tile": 1073}

rows = []
for f in files:
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    if "train_seconds" not in j:
        continue
    ds = j.get("dataset")
    rows.append({
        "ds": ds, "model": j.get("model"), "ep": j.get("epochs"),
        "bs": j.get("batch_size"), "img": j.get("image_size"),
        "sec": j["train_seconds"], "mIoU": (j.get("test") or {}).get("mIoU"),
        "group": os.path.relpath(f, os.path.join(ROOT, "outputs", "paper")).split(os.sep)[0],
    })

print("runs with timing:", len(rows))
agg = defaultdict(list)
for r in rows:
    agg[(r["ds"], r["model"])].append(r)

print()
print(f"{'dataset':<15}{'model':<20}{'n':>3}{'ep range':>12}{'sec/ep':>9}{'sec/1k-img-ep':>15}")
for k, v in sorted(agg.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
    ds, mo = k
    per_ep = [r["sec"] / r["ep"] for r in v if r["ep"]]
    n_img = N_IMG.get(ds, 0)
    per_1k = [r["sec"] / r["ep"] / (n_img / 1000.0) for r in v if r["ep"] and n_img]
    eps = sorted({r["ep"] for r in v if r["ep"]})
    print(f"{str(ds):<15}{str(mo):<20}{len(v):>3}"
          f"{str(eps[0])+'-'+str(eps[-1]) if len(eps)>1 else str(eps[0]):>12}"
          f"{sum(per_ep)/len(per_ep):>9.1f}"
          f"{(sum(per_1k)/len(per_1k)) if per_1k else float('nan'):>15.1f}")

print()
print("Groups present:", sorted({r['group'] for r in rows}))
