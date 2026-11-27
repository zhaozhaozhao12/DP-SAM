"""训练吞吐瓶颈剖析（纯 CPU 侧测量，不干扰正在跑的 GPU 训练）。

目的：每 epoch 354 s（E2 基线）对 408 个 batch 而言偏慢，GPU 利用率实测仅
15~96% 剧烈波动、功耗只有 28~42 W（满血应 80 W+），怀疑瓶颈不在 GPU 计算。
本脚本把 CPU 侧的代价单独剥出来，与 GPU 侧实测对比，定位真正的瓶颈。

测量项：
  1) 单次 __getitem__ 耗时（含 imread / augment / resize）
  2) DataLoader 迭代吞吐（4 workers / pin_memory / persistent）
  3) 以上两项换算出的每 epoch 理论下限 vs 实测 354 s 的差额（= GPU 侧耗时）
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from _common import _cast, make_config  # noqa: E402
from dpsam.data.datasets import build_dataset  # noqa: E402
from dpsam.utils.accel import build_loader, select_device  # noqa: E402

try:
    from dpsam.data.datasets import collate_fn
except Exception:  # pragma: no cover
    from dpsam.data.collate import collate_fn  # type: ignore


def bench_getitem(ds, n=60, warm=10):
    idxs = list(range(len(ds)))
    for i in range(warm):
        ds[idxs[i % len(idxs)]]
    t0 = time.perf_counter()
    for i in range(n):
        ds[idxs[(i + warm) % len(idxs)]]
    dt = (time.perf_counter() - t0) / n
    return dt * 1000.0


def bench_loader(loader, n_batches=40, warm=5):
    it = iter(loader)
    for _ in range(warm):
        next(it)
    t0 = time.perf_counter()
    for _ in range(n_batches):
        next(it)
    dt = (time.perf_counter() - t0) / n_batches
    return dt * 1000.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="NEU-Seg")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--ckpt", default="outputs/paper/E2_baseline/dpsam/best.pth")
    p.add_argument("--measured-epoch-s", type=float, default=354.0,
                   help="实测每 epoch 秒数（E2 基线 train_seconds/12）")
    a = p.parse_args()

    ck = a.ckpt
    rc_path = os.path.join(os.path.dirname(os.path.abspath(ck)), "run_config.json")
    ov = {}
    if os.path.isfile(rc_path):
        rc = json.load(open(rc_path, encoding="utf-8"))
        ov = {k: _cast(v) for k, v in (rc.get("overrides") or {}).items()}
        if "lora.target_modules" in ov and not isinstance(ov["lora.target_modules"], tuple):
            ov["lora.target_modules"] = tuple(ov["lora.target_modules"])

    class Args:  # 最小命名空间
        dataset = a.dataset
        data_root = ""
        image_size = a.image_size
        num_classes = 0
        sam_ckpt = ""
        device = "auto"
        seed = 42
        ckpt = ck
        output = "outputs"
        num_workers = a.num_workers
        lite = False

    cfg = make_config(Args(), ov)
    dev = select_device("auto")

    tr = build_dataset(cfg, "train")
    va = build_dataset(cfg, "val")
    n_tr, n_va = len(tr), len(va)
    b_tr = n_tr // a.batch_size
    b_va = (n_va + a.batch_size - 1) // a.batch_size

    print("=" * 72)
    print("训练吞吐瓶颈剖析（CPU 侧）")
    print("=" * 72)
    print(f"数据集 {cfg.data.dataset}")
    print(f"train 样本 {n_tr} → {b_tr} batch | val 样本 {n_va} → {b_va} batch (bs={a.batch_size})")
    print(f"实测每 epoch 墙钟 = {a.measured_epoch_s:.1f} s  →  {a.measured_epoch_s/ (b_tr+b_va) *1000:.0f} ms/batch")
    print()

    gi_tr = bench_getitem(tr)
    gi_va = bench_getitem(va)
    print(f"1) 单次 __getitem__ 耗时（串行、含 imread+augment+resize）")
    print(f"     train : {gi_tr:8.2f} ms")
    print(f"     val   : {gi_va:8.2f} ms")
    print(f"   若完全串行，每 epoch 数据准备 = {(n_tr*gi_tr + n_va*gi_va)/1000:8.1f} s")
    print()

    tr_loader = build_loader(tr, a.batch_size, dev, shuffle=True,
                             num_workers=a.num_workers, collate_fn=collate_fn, drop_last=True)
    va_loader = build_loader(va, a.batch_size, dev, shuffle=False,
                             num_workers=a.num_workers, collate_fn=collate_fn)
    lb_tr = bench_loader(tr_loader)
    lb_va = bench_loader(va_loader)
    print(f"2) DataLoader 迭代吞吐（workers={a.num_workers}, persistent+prefetch=4）")
    print(f"     train : {lb_tr:8.2f} ms/batch")
    print(f"     val   : {lb_va:8.2f} ms/batch")
    agg = (b_tr * lb_tr + b_va * lb_va) / 1000.0
    print(f"   数据侧合计 ≈ {agg:8.1f} s/epoch")
    print()

    epi = b_tr + b_va
    gpu_side = a.measured_epoch_s - agg
    print("3) 拆分结论")
    print(f"   每 epoch 总墙钟        : {a.measured_epoch_s:8.1f} s")
    print(f"   数据侧（可被 prefetch 掩盖的部分）: {agg:8.1f} s  ({agg/a.measured_epoch_s*100:5.1f}%)")
    print(f"   GPU/计算侧剩余         : {gpu_side:8.1f} s  ({gpu_side/a.measured_epoch_s*100:5.1f}%)")
    print(f"   → 平均每 batch GPU 侧  : {gpu_side/epi*1000:8.1f} ms")
    print()
    if agg / a.measured_epoch_s > 0.4:
        print("   【判定】数据侧占比 > 40%，瓶颈偏 CPU/DataLoader：")
        print("          优先加 num_workers / 开 io 加速 / 降 augment 代价。")
    else:
        print("   【判定】数据侧占比 < 40%，瓶颈在 GPU 侧的前向/反向：")
        print("          嫌疑最大的是 InputAdapter（CLAHE 直方图 + Scharr）参与前反向，")
        print("          大量小 kernel launch → GPU 利用率波动、吞吐上不去。")


if __name__ == "__main__":
    main()
