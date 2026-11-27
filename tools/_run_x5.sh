#!/usr/bin/env bash
# X5：unsharp 增益是否具有模型家族特异性？
#
# X4 回答"DP-SAM 的 +1.8 是否复现"；X5 回答"是不是只有 DP-SAM 会受益"。
# 若 6 个对照模型（5 个卷积系 + SegFormer-B0）同样受益，则结论退化为
# "锐化是通用增强"，机制解释（冻结 ViT 高频饥饿）就不成立。
#
# 全部使用 E2_baseline 下同一批检查点（与主对比表同源），NEU-Seg test。

set -u
cd "C:/Users/52781/WorkBuddy/视觉分割论文/DP-SAM" || exit 1

export KMP_DUPLICATE_LIB_OK=TRUE
PY="C:/Users/52781/anaconda3/envs/pytorch_2.4_gpu/python.exe"
ROOT="outputs/paper/X5_family"
mkdir -p "$ROOT"

for m in unet fcn_r50 deeplabv3_r50 deeplabv3_mbv3 lraspp_mbv3 segformer_b0; do
  ckpt="outputs/paper/E2_baseline/${m}/best.pth"
  if [ ! -f "$ckpt" ]; then
    echo "[X5] 跳过 $m —— 无检查点"
    continue
  fi
  echo "[X5] $(date +%H:%M:%S) 开始 $m"
  "$PY" tools/eval_corrupt.py \
      --model "$m" --dataset NEU-Seg --ckpt "$ckpt" \
      --corrupt unsharp --level all \
      --per-image --save-dir "$ROOT/$m" \
      > "$ROOT/${m}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[X5] $(date +%H:%M:%S) $m 失败（退出码 $rc）"
  else
    echo "[X5] $(date +%H:%M:%S) $m 完成"
  fi
done

echo "[X5] $(date +%H:%M:%S) 全部完成"
