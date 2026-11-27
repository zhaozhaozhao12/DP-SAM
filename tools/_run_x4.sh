#!/usr/bin/env bash
# X4：免训练固定 unsharp 的多种子 / 多模型 / 多数据集复现
#
# 目的：阶段 3 的 a 扫描（DP-SAM +1.80 @ a=2，DeepLabV3-R50 −19.35）只用了
#      单个 seed 42 的检查点。本项目已测得 NEU-Seg test 的 3-seed mIoU 噪声
#      sd = 0.498，单点结论不足以支撑论文主张。
#      由于 unsharp 是免训练前置算子，复制成本≈一次前向评估（~110 s/检查点）。
#
# 设计：
#   - DP-SAM   用 3 个独立训练的检查点（seed 42 / 0 / 1）→ 给 mean ± sd
#   - DeepLabV3-R50 用 3 个不同来源的检查点（E2 参考 / A3 e24 / E6 s123）
#     → 检验"CNN 被锐化摧毁"是否只是某个权重的偶然
#   - 另在 GC10-DET 与 Magnetic-Tile 上各跑 1 组 → 跨数据集外推
#   - 每档保存 840 张逐图指标，供配对 t 检验（n=840，灵敏度远高于 seed 级）
#
# 注意：eval_corrupt.py 会把 ("none", 0) 强制放在最前，因此每个进程都会
#       顺带产出该检查点自己的 clean 参照，配对检验端点天然对齐。

set -u
cd "C:/Users/52781/WorkBuddy/视觉分割论文/DP-SAM" || exit 1

export KMP_DUPLICATE_LIB_OK=TRUE
PY="C:/Users/52781/anaconda3/envs/pytorch_2.4_gpu/python.exe"
ROOT="outputs/paper/X4_unsharp"
mkdir -p "$ROOT"

run_one () {  # $1=tag  $2=model  $3=dataset  $4=ckpt
  local tag="$1" model="$2" ds="$3" ckpt="$4"
  if [ ! -f "$ckpt" ]; then
    echo "[X4] 跳过 $tag —— 检查点不存在：$ckpt"
    return 0
  fi
  echo "[X4] $(date +%H:%M:%S) 开始 $tag  ($model @ $ds)"
  # --level 只接受单个数值或 "all"；用 all 跑完整 a 曲线（0.5/1/2/3/4 + clean），
  # 每个检查点约 6 个条件。模型只加载一次，档位间复用。
  "$PY" tools/eval_corrupt.py \
      --model "$model" --dataset "$ds" --ckpt "$ckpt" \
      --corrupt unsharp --level all \
      --per-image --save-dir "$ROOT/$tag" \
      > "$ROOT/${tag}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[X4] $(date +%H:%M:%S) $tag 失败（退出码 $rc）"
  else
    echo "[X4] $(date +%H:%M:%S) $tag 完成"
  fi
}

# ---------------- NEU-Seg：DP-SAM 三个独立 seed ----------------
run_one neu_dpsam_s42  dpsam         NEU-Seg        outputs/paper/E2_baseline/dpsam/best.pth
run_one neu_dpsam_s0   dpsam         NEU-Seg        outputs/paper/E2_seed0/best.pth
run_one neu_dpsam_s1   dpsam         NEU-Seg        outputs/paper/E2_seed1/best.pth

# ---------------- NEU-Seg：DeepLabV3-R50 三个不同来源 ----------------
run_one neu_dl3_ref    deeplabv3_r50 NEU-Seg        outputs/paper/E2_baseline/deeplabv3_r50/best.pth
run_one neu_dl3_e24    deeplabv3_r50 NEU-Seg        outputs/paper/A3_epoch_budget/deeplabv3_r50_e24/best.pth
run_one neu_dl3_s123   deeplabv3_r50 NEU-Seg        outputs/paper/E6_seed/deeplabv3_r50_s123/best.pth

# ---------------- 跨数据集外推 ----------------
run_one gc10_dpsam     dpsam         GC10-DET       outputs/paper/E3_transfer/gc10_dpsam/best.pth
run_one gc10_dl3       deeplabv3_r50 GC10-DET       outputs/paper/E3_transfer/gc10_deeplabv3_r50/best.pth
run_one mt_dpsam       dpsam         Magnetic-Tile  outputs/paper/E3_transfer/mt_dpsam/best.pth
run_one mt_dl3         deeplabv3_r50 Magnetic-Tile  outputs/paper/E3_transfer/mt_deeplabv3_r50/best.pth

echo "[X4] $(date +%H:%M:%S) 全部完成"
