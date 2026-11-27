#!/usr/bin/env bash
# X4b：把免训练锐化的复现搬到稿件主协议（24 epoch 匹配预算）的权重上。
#
# X4 的 NEU-Seg 结论（DP-SAM +1.56±0.26 @ a=2，DeepLabV3-R50 −18.35±3.05）
# 建立在 12-epoch 的 E2 检查点上；MVA 稿件的头条对比跑在 24-epoch 匹配预算。
# 两协议不可混用，因此锐化结论若想进稿件，必须在 24-epoch 权重上独立复现。
#
# 另外 X4 的 GC10-DET / Magnetic-Tile 用的是 E3_transfer 的短预算权重
# （15 / 12 epoch，test 19.30 / 18.59），并非稿件主协议；本脚本改用
# A4_mt_budget / A7_seeds 的 24-epoch 权重重跑，以判断"锐化在 MT 上无效"
# 是真结论还是短预算的假象。GC10-DET 无 24-epoch 的 dpsam 权重，保留 E3
# 版本并标注为探索性。
#
# 检查点清单（NEU-Seg / Magnetic-Tile，24 epoch）：
#   NEU  dpsam        A3_epoch_budget/dpsam_e24 (s42)  A7_seeds/neu_dpsam_e24_s123
#   NEU  dl3_r50      A3_epoch_budget/deeplabv3_r50_e24  A7_seeds/neu_deeplabv3_r50_e24_s123
#   NEU  lraspp_mbv3  A3_epoch_budget/lraspp_mbv3_e24（单 seed）
#   MT   dpsam        A4_mt_budget/dpsam_e24 (s42)     A7_seeds/mt_dpsam_e24_s123
#   MT   dl3_r50      A4_mt_budget/deeplabv3_r50_e24
#   MT   lraspp_mbv3  A4_mt_budget/lraspp_mbv3_e24

set -u
cd "C:/Users/52781/WorkBuddy/视觉分割论文/DP-SAM" || exit 1

export KMP_DUPLICATE_LIB_OK=TRUE
PY="C:/Users/52781/anaconda3/envs/pytorch_2.4_gpu/python.exe"
ROOT="outputs/paper/X4b_unsharp_e24"
mkdir -p "$ROOT"

run_one () {  # $1=tag $2=model $3=dataset $4=ckpt
  local tag="$1" model="$2" ds="$3" ckpt="$4"
  if [ ! -f "$ckpt" ]; then
    echo "[X4b] 跳过 $tag —— 无检查点 $ckpt"; return 0
  fi
  echo "[X4b] $(date +%H:%M:%S) 开始 $tag ($model @ $ds)"
  "$PY" tools/eval_corrupt.py --model "$model" --dataset "$ds" --ckpt "$ckpt" \
      --corrupt unsharp --level all --per-image --save-dir "$ROOT/$tag" \
      > "$ROOT/${tag}.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && echo "[X4b] $(date +%H:%M:%S) $tag 失败($rc)" \
                || echo "[X4b] $(date +%H:%M:%S) $tag 完成"
}

# ---- NEU-Seg，24 epoch ----
run_one neu_dpsam_s42   dpsam         NEU-Seg       outputs/paper/A3_epoch_budget/dpsam_e24/best.pth
run_one neu_dpsam_s123  dpsam         NEU-Seg       outputs/paper/A7_seeds/neu_dpsam_e24_s123/best.pth
run_one neu_dl3_s42     deeplabv3_r50 NEU-Seg       outputs/paper/A3_epoch_budget/deeplabv3_r50_e24/best.pth
run_one neu_dl3_s123    deeplabv3_r50 NEU-Seg       outputs/paper/A7_seeds/neu_deeplabv3_r50_e24_s123/best.pth
run_one neu_lraspp_s42  lraspp_mbv3   NEU-Seg       outputs/paper/A3_epoch_budget/lraspp_mbv3_e24/best.pth

# ---- Magnetic-Tile，24 epoch ----
run_one mt_dpsam_s42    dpsam         Magnetic-Tile outputs/paper/A4_mt_budget/dpsam_e24/best.pth
run_one mt_dpsam_s123   dpsam         Magnetic-Tile outputs/paper/A7_seeds/mt_dpsam_e24_s123/best.pth
run_one mt_dl3_s42      deeplabv3_r50 Magnetic-Tile outputs/paper/A4_mt_budget/deeplabv3_r50_e24/best.pth
run_one mt_lraspp_s42   lraspp_mbv3   Magnetic-Tile outputs/paper/A4_mt_budget/lraspp_mbv3_e24/best.pth

echo "[X4b] $(date +%H:%M:%S) 全部完成"
