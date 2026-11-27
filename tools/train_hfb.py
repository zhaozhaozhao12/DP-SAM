# -*- coding: utf-8 -*-
"""
P-3 探路：可学习高频支路（HFB）vs 固定 unsharp
=============================================================================
从 E2_baseline 已训练好的 best.pth 出发，其余全部冻结，只训练新增模块。

三个臂（唯一变量是「训练什么」）
-----------------------------------------------------------------------------
    placebo  不加 HFB，只继续训练 InputAdapter 原有的 1×1 卷积 + BN。
             用途：分离「继续训练本身」带来的增益。若该臂也涨，
             则 HFB 臂的增益必须扣掉它才是 HFB 的真实贡献。
    hfb0     HFB 门控初值 0（初始等价原模型），只训练 HFB。
    hfb1     HFB 门控初值 1（初始等价固定 unsharp a=1），只训练 HFB。

判据
-----------------------------------------------------------------------------
    固定 unsharp 是免训练的一行预处理，干净图上给 DP-SAM +1.67（75.36→77.03）。
    因此可学习版本只有在 **test mIoU 超过 77.03** 时才有存在价值；
    否则应如实写成负面结果（"learned 高频支路未能超越固定预处理"）。

Usage:
    python tools/train_hfb.py --arm hfb0 --epochs 12 --lr 1e-2 \
        --ckpt outputs/paper/E2_baseline/dpsam/best.pth \
        --output outputs/paper/P3_hfb/hfb0

    # 数值等价性自检（不训练，CPU 即可）
    python tools/train_hfb.py --check-equiv
"""

import argparse
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch                                                     # noqa: E402
import torch.nn as nn                                            # noqa: E402

from _common import (CLASS_NAMES, _cast, add_common_args,        # noqa: E402
                     make_config, make_loaders, make_model,
                     parse_overrides)
from dpsam.data.datasets import build_dataset, collate_fn        # noqa: E402
from dpsam.engine.evaluator import evaluate                      # noqa: E402
from dpsam.engine.trainer import Trainer                         # noqa: E402
from dpsam.metrics.seg_metrics import format_metrics             # noqa: E402
from dpsam.utils.accel import build_loader, empty_cache, select_device  # noqa: E402
from dpsam.utils.checkpoint import load_checkpoint               # noqa: E402


# ---------------------------------------------------------------------------
# 冻结 BN 的 running stats
# ---------------------------------------------------------------------------
def patch_frozen_bn(model):
    """让「参数不参与训练」的 BN 在 train() 下也保持 eval 行为。

    只训练 14 个新增参数时，其余模块里的 BatchNorm 仍会在 train 模式下
    用当前批次更新 running_mean / running_var。这些统计量一旦漂移，
    验证与测试的归一化基准就变了，测到的增益里会混进「统计量重估」，
    而那不是 HFB 的贡献。Trainer 每轮都会调 model.train(True)，
    因此这里包装 train()，在切回训练模式后把冻结的 BN 重新置为 eval。
    """
    orig_train = model.train

    def _train(mode=True):
        out = orig_train(mode)
        if mode:
            for m in model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d,
                                  nn.SyncBatchNorm)):
                    if not any(p.requires_grad for p in m.parameters()):
                        m.eval()
        return out

    model.train = _train
    return model


# ---------------------------------------------------------------------------
# run_config 回放
# ---------------------------------------------------------------------------
def _load_run_overrides(ckpt_path):
    """取回训练时的 overrides——LoRA 秩、损失权重、数据增强都在里面。"""
    d = os.path.dirname(os.path.abspath(ckpt_path))
    rc = os.path.join(d, "run_config.json")
    if not os.path.isfile(rc):
        return {}
    with open(rc, "r", encoding="utf-8") as f:
        cfg_json = json.load(f)
    out = {}
    for k, v in (cfg_json.get("overrides", {}) or {}).items():
        try:
            out[k] = _cast(v)
        except Exception:
            out[k] = v
    if "lora.target_modules" in out and not isinstance(
            out["lora.target_modules"], tuple):
        out["lora.target_modules"] = tuple(out["lora.target_modules"])
    return out


# ---------------------------------------------------------------------------
# 数值等价性自检
# ---------------------------------------------------------------------------
def check_equiv():
    """验证 HFB 的两个初值端点确实等价于「恒等」与「固定 unsharp a=1」。

    这条不变量若不成立，后面「learned vs fixed」的全部比较都失去意义，
    所以放在训练之前显式检查，而不是靠肉眼观察曲线。
    """
    import numpy as np
    from dpsam.data.corruptions import unsharp
    from dpsam.models.high_freq_branch import HighFrequencyBranch

    rng = np.random.default_rng(0)
    H = W = 128
    # 用平滑 + 边缘的合成图，避免纯噪声下高频残差处处饱和
    yy, xx = np.mgrid[0:H, 0:W]
    img = (0.5 + 0.25 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
           + 0.15 * (xx > W // 2))
    img = np.clip(img, 0, 1).astype(np.float32)
    # 两条路径必须喂**同一份**输入。固定 unsharp 作用在 uint8 图像上，
    # 量化误差最大 1/255，而 I + (I − blur) 会把该误差放大约 2 倍；
    # 若 HFB 侧喂未量化的 float，就会凭空多出 2/255 的“偏差”。
    q8 = np.round(img * 255.0).astype(np.uint8)
    g = torch.from_numpy(q8.astype(np.float32) / 255.0)[None, None]

    ok = True

    # ① gamma_init=0 → 恒等
    m0 = HighFrequencyBranch(gamma_init=0.0, learn_mix=False).eval()
    with torch.no_grad():
        d0 = (m0(g) - g).abs().max().item()
    print(f"[equiv] gamma0=0  最大偏差 = {d0:.6f}  (应 ≈ 0)")
    ok &= d0 < 1e-6

    # ② gamma_init=1 → 固定 unsharp a=1（cv2 实现，σ=1.2）
    m1 = HighFrequencyBranch(gamma_init=1.0, learn_mix=False).eval()
    ref = unsharp(q8, 1.0) / 255.0
    ref_t = torch.from_numpy(ref.astype(np.float32))[None, None]
    with torch.no_grad():
        out1 = m1(g)
    # 边界 8 px 受填充方式影响（cv2 用 BORDER_REFLECT_101，此处用 replicate），
    # 只在内部区域比较。
    # 另外：固定 unsharp 的输出落在 uint8 格点上（算子内做了 round），
    # 而 HFB 是浮点输出，直接相减会把 ±0.5 灰阶的取整差也算进来。
    # 因此主判据放在**量化到同一 8bit 网格之后**，未量化的实值偏差仅作参考。
    sl = (slice(None), slice(None), slice(8, H - 8), slice(8, W - 8))
    d_raw = (out1[sl] - ref_t[sl]).abs().max().item() * 255
    d_q = (torch.round(out1[sl] * 255) / 255 - ref_t[sl]).abs().max().item() * 255
    print(f"[equiv] gamma0=1  实值偏差 {d_raw:.3f}/255（含取整，参考）")
    print(f"[equiv] gamma0=1  量化到 8bit 后偏差 = {d_q:.3f}/255  (应 ≤ 1)")
    ok &= d_q <= 1.0

    # ③ 多尺度权重默认只用 σ=1.2
    print(f"[equiv] 默认 mix 权重 = {m1.mix.tolist()}  (应为 [0,1,0])")
    ok &= list(m1.mix.tolist()) == [0.0, 1.0, 0.0]

    # ④ 真实图上整条管线：HFB(γ=1)+min-max  应等于  固定 unsharp+min-max
    #    这条断言防的是「归一化顺序不同」——那会让两臂失去共同起点。
    import glob
    from dpsam.data.preprocess import imread
    files = sorted(glob.glob(os.path.join("data", "NEU-Seg", "images",
                                          "*.jpg")))[:20]
    if files:
        devs = []
        for fp in files:
            x01 = np.asarray(imread(fp)).astype(np.float32)
            u = unsharp(x01, 1.0) / 255.0
            A = (u - u.min()) / (u.max() - u.min() + 1e-8)
            with torch.no_grad():
                b = m1(torch.from_numpy(x01)[None, None])[0, 0].numpy()
            B = (b - b.min()) / (b.max() - b.min() + 1e-8)
            devs.append(float(np.abs(A - B).mean()))
        dv = float(np.mean(devs)) * 255
        print(f"[equiv] 真实图 {len(files)} 张：整条管线平均偏差 {dv:.2f}/255 "
              f"(应 < 2)")
        ok &= dv < 2.0
    else:
        print("[equiv] 跳过真实图检查（未找到 data/NEU-Seg/images）")

    print("[equiv] 结果：" + ("通过" if ok else "不通过"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser("P-3: learnable high-frequency branch")
    add_common_args(p)
    p.add_argument("--arm", type=str, default="hfb0",
                   choices=["placebo", "hfb0", "hfb1"],
                   help="placebo=只训 InputAdapter；hfb0/hfb1=只训 HFB")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-4,
                   help="AdamW 每步更新量约为一个 lr，而 HFB 参数的梯度量级只有 1e-3；\n"
                        "                        8 epoch × 408 步 ≈ 3.3e3 步，lr=1e-2 会让门控漂移出\n"
                        "                        合理范围（实测后续轮次全部变差，best 停在第 1 轮）。")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--amp", type=int, default=0,
                   help="默认**关闭** AMP。实测该实验在 fp16 下每一步都被\n"
                        "                        GradScaler 判为 inf 而跳过更新（缩放因子 32768→256 逐\n"
                        "                        步减半，optimizer.step 执行 0 次），跑满几个 epoch 后\n"
                        "                        参数与初始化完全一致。14 个参数用不到半精度的收益，\n"
                        "                        因此改用 fp32。")
    p.add_argument("--check-equiv", action="store_true",
                   help="只做数值等价性自检，不训练")
    p.add_argument("--no-test-eval", action="store_true")
    args, unknown = p.parse_known_args()

    if args.check_equiv:
        return check_equiv()

    overrides = parse_overrides(unknown)
    # 训练设置全部回放 E2_baseline，保证与 75.36 那条基线同构
    base_ov = _load_run_overrides(args.ckpt)
    base_ov.pop("train.save_dir", None)

    arm_cfg = {
        # 安慰剂：不加新模块，只继续训练原有的 1×1 卷积 + BN
        "placebo": {"hfb.enabled": False,
                    "train.train_input_adapter": True,
                    "train.train_hfb": False},
        # 门控从 0 开始：起点严格等于原模型
        "hfb0": {"hfb.enabled": True, "hfb.gamma_init": 0.0,
                 "train.train_input_adapter": False,
                 "train.train_hfb": True},
        # 门控从 1 开始：起点严格等于固定 unsharp a=1
        "hfb1": {"hfb.enabled": True, "hfb.gamma_init": 1.0,
                 "train.train_input_adapter": False,
                 "train.train_hfb": True},
    }[args.arm]

    # 其余模块一律冻结：唯一变量就是 HFB（或安慰剂臂的 InputAdapter）
    frozen = {"train.train_lora": False, "train.train_dpg": False,
              "train.train_prompt_encoder": False, "train.train_decoder": False,
              "train.train_encoder": False,
              # EMA 对十几个参数没有意义，且它的 restore 路径曾出过问题
              "train.use_ema": False}
    overrides = {**base_ov, **arm_cfg, **frozen, **overrides}

    cfg = make_config(args, overrides)
    cfg.train.epochs = args.epochs
    cfg.train.lr = args.lr
    cfg.train.weight_decay = args.weight_decay
    cfg.train.warmup_epochs = args.warmup_epochs
    cfg.train.amp = bool(args.amp)
    cfg.train.val_interval = 1
    os.makedirs(cfg.train.save_dir, exist_ok=True)

    with open(os.path.join(cfg.train.save_dir, "config.json"), "w",
              encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(cfg.train.save_dir, "arm.json"), "w",
              encoding="utf-8") as f:
        json.dump({"arm": args.arm, "base_ckpt": args.ckpt,
                   "epochs": args.epochs, "lr": args.lr,
                   "seed": args.seed}, f, ensure_ascii=False, indent=2)

    # 默认 num_workers=0（run_config 里如此）时数据加载与增强完全串行，
    # 单 epoch 约 437 s；开多进程可把 GPU 等待数据的时间压掉。
    train_loader, val_loader = make_loaders(cfg, num_workers=args.num_workers)
    model, device = make_model(cfg, ckpt=args.ckpt)
    model = patch_frozen_bn(model)

    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Arm] {args.arm} | 可训练参数 {n_tr} | "
          f"base={args.ckpt} | epochs={args.epochs} lr={args.lr}")
    for n, p_ in model.named_parameters():
        if p_.requires_grad:
            print(f"       可训练张量：{n} {tuple(p_.shape)}")

    trainer = Trainer(model, cfg, class_names=CLASS_NAMES.get(args.dataset),
                      device=device)

    # 记录 HFB 参数的演化轨迹。十几个参数的模块若学坏，曲线上看得见原因；
    # 若只看最终 mIoU，就无法区分「没学到」与「学过头」。
    hfb_hist = []
    hfb = getattr(model.input_adapter, "hfb", None)
    if hfb is not None:
        state = {"n": 0}

        def _hook(opt, *a, **kw):
            state["n"] += 1
            if state["n"] % 40 == 0:
                with torch.no_grad():
                    hfb_hist.append({
                        "step": state["n"],
                        "gamma": (float(hfb.gamma) if hfb.gamma is not None
                                  else None),
                        "mix": [round(float(v), 4) for v in hfb.mix.flatten()],
                        "conv_center": round(float(hfb.conv.weight[0, 0, 1, 1]), 4),
                        "conv_abs_sum": round(float(hfb.conv.weight.abs().sum()), 4),
                    })

        trainer.optimizer.register_step_post_hook(_hook)

    t0 = time.time()
    trainer.fit(train_loader, val_loader)
    result_hfb_hist = hfb_hist

    # ---------------- test 评估 ----------------
    result = {"arm": args.arm, "dataset": args.dataset, "seed": args.seed,
              "epochs": args.epochs, "lr": args.lr,
              "trainable_params": n_tr,
              "best_val_mIoU": trainer.best_miou,
              "history": trainer.history,
              "hfb_trace": result_hfb_hist,
              "train_seconds": round(time.time() - t0, 1)}

    # 训练结束时的参数（best.pth 可能停在第 1 轮，看不出漂移终点）
    if hfb is not None:
        with torch.no_grad():
            result["hfb_final"] = {
                "gamma": (float(hfb.gamma) if hfb.gamma is not None else None),
                "mix": [round(float(v), 4) for v in hfb.mix.flatten()],
                "conv_center": round(float(hfb.conv.weight[0, 0, 1, 1]), 4),
                "conv_abs_sum": round(float(hfb.conv.weight.abs().sum()), 4),
            }
        print(f"[HFB] 训练结束参数：{result['hfb_final']}")

    if not args.no_test_eval:
        best = os.path.join(cfg.train.save_dir, "best.pth")
        if os.path.isfile(best):
            info = load_checkpoint(best, model, map_location="cpu",
                                   strict=False)
            print(f"[Test] 载入 best.pth（val mIoU "
                  f"{info['metrics'].get('mIoU', '?')}）")
        model.eval()
        ds = build_dataset(cfg, "test")
        loader = build_loader(ds, cfg.eval.batch_size, device, shuffle=False,
                              num_workers=cfg.data.num_workers,
                              collate_fn=collate_fn)
        metrics = evaluate(model, loader, cfg,
                           class_names=CLASS_NAMES.get(args.dataset),
                           device=device, save_vis=False,
                           max_detail_samples=None, per_image=True)
        print(format_metrics(metrics, CLASS_NAMES.get(args.dataset)))
        result["test_metrics"] = {k: v for k, v in metrics.items()
                                  if k != "per_image"}
        empty_cache(device)

    with open(os.path.join(cfg.train.save_dir, "result.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"[Done] {cfg.train.save_dir} | test mIoU = "
          f"{result.get('test_metrics', {}).get('mIoU', '未评估')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
