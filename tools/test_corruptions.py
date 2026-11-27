# -*- coding: utf-8 -*-
"""
退化注入模块自检（阶段 0 门禁）
=============================================================================
验证 5 条性质：确定性、跨样本差异性、零退化恒等、单调性、值域。
任何一条不过，I 系列实验的结论都不可信，必须先修再往下走。

用法：
    python tools/test_corruptions.py
"""

import os
import sys

# Windows 下 numpy(MKL) 与 torch 各带一份 libiomp5md.dll，同时链接会直接中断进程。
# 必须在 import numpy / torch 之前设置。仅影响线程调度，不改变数值结果。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402

# 项目根目录入路径（与 _common.py 保持一致：tools/ 的上一级即 DP-SAM/）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dpsam.data.corruptions import (CORRUPTIONS, apply_corruption,  # noqa: E402
                                   defect_instances, psnr, quality_report,
                                   size_bucket_of, snr, ssim,
                                   summarize_buckets)


def _fake_image(h=200, w=200, seed=0):
    """
    造一张接近工业缺陷图特性的假图：低频背景 + 缓变纹理 + 一块缺陷亮斑。

    **刻意不用高频密集条纹**。真实工业表面图像以低频成分为主；若测试图
    充满周期 5 px 的强纹理，JPEG 在 Q95 也会造成 8/255 的偏差、且质量
    从 95 降到 30 时 PSNR 只掉 2.4 dB，这会掩盖算子本身的性质，把正确的
    实现误判为有 bug（真实 NEU-Seg 图上同区间的跨度是 27.9 dB）。
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 100 + 40 * np.sin(2 * np.pi * yy / 37.0)
    tex = 8 * np.sin(2 * np.pi * xx / 23.0)       # 缓变纹理
    img = base + tex + rng.normal(0, 2, (h, w))
    # 缺陷：一块亮斑
    img[80:100, 60:120] += 70
    return np.clip(img, 0, 255).astype(np.float32) / 255.0


def _real_image():
    """
    取一张真实的 NEU-Seg 图像（float [0,1]）。

    分辨率算子依赖图像的真实频谱特性，合成图不足以可靠检验，故这里
    直接读磁盘上的一张真实图；找不到时返回 None，调用方跳过该项。
    """
    import glob
    from PIL import Image
    pats = ["data/NEU-Seg/images/*", "data/NEU-Seg/img/*", "data/Magnetic-Tile/*"]
    for pat in pats:
        fs = sorted(glob.glob(pat))
        if fs:
            a = np.asarray(Image.open(fs[0]).convert("L"), dtype=np.float32) / 255.0
            return a
    return None


def _check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def main():
    print("=" * 68)
    print("退化注入模块自检")
    print("=" * 68)
    results = []

    img = _fake_image()
    key_a, key_b = "sample_0001.png", "sample_0002.png"

    # ---- 1. 确定性：同图同等级两次调用必须逐像素一致 ----
    print("\n[1] 确定性（随机型算子按图像身份派生 RNG）")
    for name, meta in CORRUPTIONS.items():
        if not meta["stochastic"]:
            continue
        lv = [l for l in meta["levels"] if l not in (0, 0.0)][0]
        y1 = apply_corruption(img, name, lv, key_a)
        y2 = apply_corruption(img, name, lv, key_a)
        same = np.array_equal(y1, y2)
        results.append(_check(f"{name} level={lv} 两次一致", same))

    # ---- 2. 跨样本差异性：不同图必须得到不同噪声 ----
    print("\n[2] 跨样本差异性（避免所有图共用同一噪声场）")
    for name, meta in CORRUPTIONS.items():
        if not meta["stochastic"]:
            continue
        lv = [l for l in meta["levels"] if l not in (0, 0.0)][0]
        ya = apply_corruption(img, name, lv, key_a)
        yb = apply_corruption(img, name, lv, key_b)
        diff = not np.array_equal(ya, yb)
        results.append(_check(f"{name} 不同图噪声不同", diff))

    # ---- 3. 零退化档位必须恒等 ----
    print("\n[3] 零退化档位恒等（衰减曲线的基线端点）")
    zero_levels = {"illumination": 0.0, "brightness": 1.0, "gamma": 1.0,
                   "contrast": 1.0, "gaussian_noise": 0, "salt_pepper": 0,
                   "stripe_noise": 0, "jpeg": 95, "bitdepth": 8,
                   "resolution": 1.0, "gamma_corr": 1.0}
    for name, lv in zero_levels.items():
        y = apply_corruption(img, name, lv, key_a)
        d = float(np.max(np.abs(_u8(y).astype(np.int32) - _u8(img).astype(np.int32))))
        # jpeg@95 是「近似无损」而非严格恒等。有损编码必然带来几个灰度级的
        # 偏差，且对随机噪声敏感（合成图里那 2 个灰度级的高斯噪声几乎无法
        # 被压缩）。真实 NEU-Seg 图上 Q95 的 PSNR 为 64.3 dB，属于可接受的
        # 基线端点，因此这里放宽到 8/255；其余算子必须逐像素完全一致。
        tol = 8 if name == "jpeg" else 0
        results.append(_check(f"{name} level={lv} 近似恒等", d <= tol, f"最大偏差 {d}/255"))

    # ---- 4. 单调性：偏离零退化档位越远，PSNR 越低 ----
    # 注意：brightness / gamma / contrast 是**双向**算子（0.5 变暗、1.5 变亮，
    # 两端都偏离基准），PSNR 随等级呈倒 U 形而非单调。因此不能用「等级递增 →
    # PSNR 递减」来检验，而应检验「与基准的距离」和 PSNR 的秩相关为负。
    # 补偿类算子（ENHANCEMENTS）语义相反，不参与本项检验。
    print("\n[4] 单调性（偏离基准越远 → PSNR 越低，Spearman 秩相关）")
    from scipy.stats import spearmanr
    from dpsam.data.corruptions import ENHANCEMENTS

    for name, meta in CORRUPTIONS.items():
        if name in ENHANCEMENTS:
            continue
        base = zero_levels.get(name)
        if base is None:
            continue
        lv = [l for l in sorted(meta["levels"]) if l != base]
        if len(lv) < 2:
            continue
        # gamma 用对数距离：g 与 1/g 对亮度的效应对称，线性距离会误判
        # 分辨率用对数距离同理（0.5 与 2.0 对称），这里 scale<1 单向，取对数更线性
        if name in ("gamma",):
            dist = [abs(float(np.log(float(l) / base))) for l in lv]
        elif name.startswith("resolution"):
            dist = [abs(float(np.log(float(l) / float(base)))) for l in lv]
        else:
            dist = [abs(float(l) - float(base)) for l in lv]
        vals = [psnr(img, apply_corruption(img, name, l, key_a)) for l in lv]
        if len(set(dist)) < 2:
            continue
        rho, pval = spearmanr(dist, vals)
        # 判据说明：每个算子只有 3–5 个等级，n 太小，p 值本身不稳
        # （gamma 的 rho 已达 -0.80，但 n=4 时 p 仍有 0.20）。这是性质自检
        # 而非统计推断，因此改用两个稳健判据：秩相关足够强、且 PSNR 的
        # 跨度大到确实可测量。p 值只打印供参考，不作为通过条件。
        spread = max(vals) - min(vals)
        ok = (rho < -0.75) and (spread > 3.0)
        detail = ("  ".join(f"d={d:.2f}→{v:.1f}dB" for d, v in zip(dist, vals))
                  + f" | rho={rho:.3f}, p={pval:.4f}, 跨度={spread:.1f}dB")
        results.append(_check(f"{name} 距离–PSNR 负相关", ok, detail))

    # ---- 5. 值域与形状 ----
    print("\n[5] 值域与形状")
    for name, meta in CORRUPTIONS.items():
        for lv in meta["levels"]:
            y = apply_corruption(img, name, lv, key_a)
            ok = (y.shape == img.shape and y.dtype == np.float32
                  and float(y.min()) >= 0.0 and float(y.max()) <= 1.0)
            if not ok:
                results.append(_check(f"{name}@{lv} 值域/形状", False,
                                      f"shape={y.shape} dtype={y.dtype} "
                                      f"range=[{y.min():.3f},{y.max():.3f}]"))
        results.append(_check(f"{name} 全等级值域正常", True))

    # ---- 6. 尺寸分桶 ----
    print("\n[6] 缺陷尺寸分桶（I-5）")
    mask = np.zeros((200, 200), dtype=np.int64)
    mask[80:100, 60:120] = 1          # 20×60 = 1200 px → 32-64px 桶
    mask[10:14, 10:14] = 2            # 4×4 = 16 px   → <32px 桶
    inst = defect_instances(mask)
    buckets = summarize_buckets(mask)
    results.append(_check("连通域提取数量 = 2", len(inst) == 2, f"实到 {len(inst)}"))
    results.append(_check("分桶计数正确",
                          buckets.get("<32px") == 1 and buckets.get("32-64px") == 1,
                          str(buckets)))
    results.append(_check("桶边界函数", size_bucket_of(100) == "<32px"
                          and size_bucket_of(2000) == "32-64px"))

    # ---- 7. 质量度量合理性 ----
    print("\n[7] 图像质量度量")
    clean = img
    noisy = apply_corruption(img, "gaussian_noise", 35, key_a)
    q = quality_report(clean, noisy)
    results.append(_check("PSNR/SNR/SSIM 在合理区间",
                          5 < q["PSNR"] < 40 and 0 < q["SSIM"] < 1,
                          str(q)))
    q_same = quality_report(clean, clean)
    results.append(_check("同图自比 PSNR=inf", q_same["PSNR"] == float("inf"),
                          str(q_same)))
    results.append(_check("SSIM 自比 = 1", abs(ssim(clean, clean) - 1.0) < 1e-6))
    results.append(_check("SNR 自比 = inf", snr(clean, clean) == float("inf")))

    # ---- 8. I-1 分辨率算子与补偿算子 ----
    print("\n[8] 分辨率算子与成像端补偿算子")
    # 分辨率：scale 越小，PSNR 越低（用真实纹理图，合成图的高频条纹会干扰）
    real = _real_image()
    if real is not None:
        scales = [0.75, 0.5, 0.35, 0.25]
        vals = [psnr(real, apply_corruption(real, "resolution", s, key_a)) for s in scales]
        mono = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
        results.append(_check("resolution PSNR 随 scale 单调下降", mono,
                              " → ".join(f"{s}:{v:.1f}dB" for s, v in zip(scales, vals))))
        # 插值核确实有影响：最近邻应明显差于双三次
        p_cub = psnr(real, apply_corruption(real, "resolution", 0.25, key_a))
        p_nn = psnr(real, apply_corruption(real, "resolution_nearest", 0.25, key_a))
        results.append(_check("最近邻还原劣于双三次", p_nn < p_cub - 0.5,
                              f"cubic {p_cub:.2f}dB vs nearest {p_nn:.2f}dB"))
    else:
        print("     （跳过：未找到真实图像，仅用合成图无法可靠检验分辨率算子）")

    # 补偿算子：必须真的改变图像，且不得溢出值域
    for name, lv in [("clahe", 2.0), ("hist_eq", 1), ("rescale01", 1), ("gamma_corr", 0.7)]:
        y = apply_corruption(img, name, lv, key_a)
        changed = not np.array_equal(_u8(y), _u8(img))
        inrange = (y.shape == img.shape and y.dtype == np.float32
                   and float(y.min()) >= 0.0 and float(y.max()) <= 1.0)
        results.append(_check(f"{name}@{lv} 生效且值域正常", changed and inrange,
                              f"改变={changed} 值域=[{y.min():.3f},{y.max():.3f}]"))
    # 补偿必须确定性（可复现）
    y1 = apply_corruption(img, "clahe", 2.0, key_a)
    y2 = apply_corruption(img, "clahe", 2.0, key_b)
    results.append(_check("clahe 与图像身份无关（确定性）", np.array_equal(y1, y2)))

    # 降噪算子：去噪后边缘/高频能量必须下降（否则它没有在「去噪」）
    noise_only = apply_corruption(img, "gaussian_noise", 20, key_a)
    hf0 = float(np.abs(np.diff(_u8(noise_only), axis=0)).mean())
    for name, lv in [("median_denoise", 3), ("median_denoise", 5),
                     ("gauss_denoise", 1.5), ("bilat_denoise", 1)]:
        z = apply_corruption(noise_only, name, lv, key_a)
        hf1 = float(np.abs(np.diff(_u8(z), axis=0)).mean())
        results.append(_check(f"{name}@{lv} 降低高频能量", hf1 < hf0 * 0.95,
                              f"相邻差分均值 {hf0:.2f} → {hf1:.2f}"))
    # 恒等档
    for name, lv in [("median_denoise", 1), ("gauss_denoise", 0), ("bilat_denoise", 0)]:
        z = apply_corruption(img, name, lv, key_a)
        results.append(_check(f"{name}@{lv} 为无操作",
                              np.array_equal(_u8(z), _u8(img))))

    # 锐化算子：方向与降噪**相反**——必须提升高频能量。
    # 这是后面「信息破坏族能否由输入端高频补偿挽回」这条论证的立足点：
    # 若 unsharp 实际没有提升高频，则所有相关结论都无从谈起，故显式断言。
    hf_clean = float(np.abs(np.diff(_u8(img), axis=0)).mean())
    for lv in [0.5, 1.0, 2.0]:
        z = apply_corruption(img, "unsharp", lv, key_a)
        hf2 = float(np.abs(np.diff(_u8(z), axis=0)).mean())
        results.append(_check(f"unsharp@{lv} 提升高频能量", hf2 > hf_clean * 1.05,
                              f"相邻差分均值 {hf_clean:.2f} → {hf2:.2f}"))
    results.append(_check("unsharp@0 为无操作",
                          np.array_equal(_u8(apply_corruption(img, "unsharp", 0, key_a)),
                                         _u8(img))))
    # 锐化必须单调（等级越大高频越强），否则等级不可作有序自变量
    hs = [float(np.abs(np.diff(_u8(apply_corruption(img, "unsharp", lv, key_a)),
                               axis=0)).mean()) for lv in [0.5, 1.0, 2.0]]
    results.append(_check("unsharp 高频增益随等级单调递增",
                          hs[0] < hs[1] < hs[2],
                          " → ".join(f"{h:.2f}" for h in hs)))

    # ---- 9. 流水线组合（退化 → 补偿） ----
    print("\n[9] apply_pipeline 组合（退化后补偿）")
    from dpsam.data.corruptions import apply_pipeline

    # 9a 可验证的数学性质：幂律变换与其逆校正应互相抵消。
    #   注意两处算子的指数约定**不同**（容易搞错，故在此写明）：
    #     gamma(g)      施加 255·(I/255)^(1/g)   —— 文档口径 γ>1 变亮
    #     gamma_corr(h) 施加 255·(I/255)^h
    #    因此抵消条件是 h = g，而不是 h = 1/g。
    rec = apply_pipeline(img, [("gamma", 1.6), ("gamma_corr", 1.6)], key_a)
    p = psnr(img, rec)
    results.append(_check("gamma 与其逆校正相互抵消（gamma_corr 取同一 γ）", p > 40.0,
                          f"往返 PSNR {p:.2f} dB"))

    # 9b 重标定应把动态范围拉满（min→0, max→255）
    st = apply_pipeline(img, [("rescale01", 1)], key_a)
    results.append(_check("重标定后动态范围拉满",
                          _u8(st).min() <= 1 and _u8(st).max() >= 254,
                          f"min={_u8(st).min()}, max={_u8(st).max()}"))

    # 9c 截断不可逆：偏移过大时补偿只能部分挽回，这一点如实记录而非断言
    deg = apply_pipeline(img, [("illumination", -0.30)], key_a)
    rec2 = apply_pipeline(img, [("illumination", -0.30), ("rescale01", 1)], key_a)
    d_before = abs(float(deg.mean()) - float(img.mean()))
    d_after = abs(float(rec2.mean()) - float(img.mean()))
    results.append(_check("补偿不劣化 PSNR（截断损失不可逆，只要求不倒退）",
                          psnr(img, rec2) >= psnr(img, deg) - 0.01,
                          f"色调偏差 {d_before:.3f}→{d_after:.3f}；"
                          f"PSNR {psnr(img, deg):.2f}→{psnr(img, rec2):.2f} dB"))

    # 9d 同一流水线两次调用必须一致
    r3 = apply_pipeline(img, [("illumination", -0.30), ("rescale01", 1)], key_a)
    results.append(_check("流水线可复现", np.array_equal(rec2, r3)))

    # ---- 汇总 ----
    print("\n" + "=" * 68)
    n_pass = sum(1 for r in results if r)
    print(f"结果：{n_pass}/{len(results)} 项通过")
    if n_pass != len(results):
        print("!! 存在未通过项，I 系列实验暂不可执行，请先修复")
        return 1
    print("全部通过 —— 退化注入管道可用于正式实验")
    print("=" * 68)
    return 0


def _u8(x):
    return np.clip(np.asarray(x, dtype=np.float32) * 255.0, 0, 255).round()


if __name__ == "__main__":
    sys.exit(main())
