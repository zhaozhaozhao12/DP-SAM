# -*- coding: utf-8 -*-
"""SoftIoU 集成自检：验证 ①λ=0 时路径逐位无损 ②λ>0 时数值正确 ③极值行为。"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from configs.default import LossCfg  # noqa: E402
from dpsam.losses.composite import DPSAMLoss  # noqa: E402
from dpsam.losses.softiou import soft_iou_loss  # noqa: E402

torch.manual_seed(0)
ok = True


def check(name, cond, extra=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok &= bool(cond)


print("=== ① soft_iou_loss 解析性质 ===")
# 完全一致 -> 0
p = torch.full((2, 1, 4, 4), 0.9)
y = torch.ones(2, 1, 4, 4)
v = soft_iou_loss(p, y).item()
check("预测 0.9 × 真值 1 → IoU=0.9，损失≈0.1", abs(v - 0.1) < 1e-4, f"得 {v:.6f}")

# 完全不重叠 -> 1
p2 = torch.zeros(2, 1, 4, 4)
check("零预测 vs 全真值 → 损失=1", abs(soft_iou_loss(p2, y).item() - 1.0) < 1e-6)

# valid 掩码生效：全遮掉后分子分母皆为 0，损失应退化为 0（无有效像素即不贡献），
# 关键是**不能出现 NaN**（eps 同时加在分子分母上，比值收敛到 1）
mask = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
v3 = soft_iou_loss(p, y, valid=mask).item()
check("valid 全 False → 无 NaN 且损失=0", torch.isfinite(torch.tensor(v3)) and abs(v3) < 1e-6,
      f"得 {v3:.6f}")

# 部分掩码：只保留一半像素，结果与"裁掉另一半后重算"必须一致
half = torch.ones(2, 1, 4, 4, dtype=torch.bool)
half[:, :, :, 2:] = False
v4 = soft_iou_loss(p, y, valid=half).item()
v4_ref = soft_iou_loss(p[:, :, :, :2], y[:, :, :, :2]).item()
check("部分 valid == 裁剪后重算", abs(v4 - v4_ref) < 1e-6, f"{v4:.6f} vs {v4_ref:.6f}")

print("\n=== ② 集成：λ=0 时不得改变既有损失 ===")
B, C, H, W = 2, 4, 16, 16
logits = torch.randn(B, C, H, W)
gt = torch.randint(0, 4, (B, H, W))
gt[0, 0, 0] = 255  # 混入忽略像素，覆盖 valid 分支

cfg0 = LossCfg()                      # lam_softiou 默认 0
cfg0.label_smoothing = 0.0            # 关掉平滑，便于解析核对
L0 = DPSAMLoss(cfg0, num_classes=4)
o0 = L0(logits, gt)
manual0 = (L0.l1 * o0["focal"] + L0.l2 * o0["dice"]
           + L0.l3 * o0["boundary"] + L0.l4 * o0["dpg"])
check("λ=0：total == Σ λ_i·L_i（无 softiou 项）",
      torch.allclose(o0["total"], manual0, atol=1e-6),
      f"total={o0['total'].item():.6f} manual={manual0.item():.6f}")
check("λ=0：softiou 项恒为 0", float(o0["softiou"]) == 0.0)
check("λ=0：use_softiou 关闭（不进计算分支）", L0.use_softiou is False)

print("\n=== ③ 集成：λ>0 时正确计入 ===")
for lam in (0.5, 1.0, 2.0):
    cfg1 = LossCfg(lam_softiou=lam)
    cfg1.label_smoothing = 0.0
    L1 = DPSAMLoss(cfg1, num_classes=4)
    o1 = L1(logits, gt)
    manual1 = (L1.l1 * o1["focal"] + L1.l2 * o1["dice"]
               + L1.l3 * o1["boundary"] + L1.l4 * o1["dpg"]
               + lam * o1["softiou"])
    check(f"λ={lam}：total == Σ + λ·softiou",
          torch.allclose(o1["total"], manual1, atol=1e-6),
          f"softiou={o1['softiou'].item():.6f}")
    check(f"λ={lam}：softiou ∈ [0,1]", 0.0 <= float(o1["softiou"]) <= 1.0)
    # 除 softiou 外的各项必须与 λ=0 时逐位相同（证明未污染既有通路）
    for k in ("focal", "dice", "boundary", "dpg"):
        same = torch.allclose(o0[k], o1[k], atol=0, rtol=0)
        if not same:
            check(f"λ={lam}：{k} 与 λ=0 逐位一致", False,
                  f"{o0[k].item()} vs {o1[k].item()}")

print("\n=== ④ 梯度可达性（AMP 无关，fp32）===")
cfg2 = LossCfg(lam_softiou=1.0)
cfg2.label_smoothing = 0.0
L2 = DPSAMLoss(cfg2, num_classes=4)
lg = torch.randn(B, C, H, W, requires_grad=True)
out = L2(lg, gt)
out["total"].backward()
check("logits 收到非零梯度", lg.grad is not None and float(lg.grad.abs().sum()) > 0,
      f"|grad|={float(lg.grad.abs().sum()):.4f}")
check("梯度有限（无 inf/nan）", bool(torch.isfinite(lg.grad).all()))

print("\n总判定：", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
