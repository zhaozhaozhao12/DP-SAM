#!/bin/bash
# X1 串行队列：等当前占 GPU 的训练结束后，依次补跑 λ=0.5 与 λ=2.0。
# 之所以串行：RTX 4070 Laptop 只有 8 GB，单次训练已占 ~5.2 GB，无法并行两路。
cd "/c/Users/52781/WorkBuddy/视觉分割论文/DP-SAM" || exit 1

echo "[queue] 等待当前训练释放显存……"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -z "$used" ]; then sleep 30; continue; fi
  if [ "$used" -lt 1500 ]; then break; fi
  sleep 60
done
echo "[queue] 显存已释放（${used} MiB），开始队列"

COMMON="--dataset NEU-Seg --epochs 12 --batch-size 8 --lr 5e-4 --weight-decay 1e-4 \
--warmup-epochs 2 --no-ema --sam-ckpt weights/sam_vit_b_01ec64.pth --image-size 256 \
--loss.lam_boundary=0.5 --loss.lam_dpg=0.5 --loss.label_smoothing=0.05 \
--loss.use_tversky=True --loss.lam_tversky=0.3 --loss.tversky_alpha=0.3 --loss.tversky_beta=0.7 \
--lora.target_modules=('q','v')"

# 只补跑 λ=0.5，不再跑 λ=2.0。
# 依据（2026-10-14 实测，同口径 val best 对照）：
#   E2 基线   epoch 12：val mIoU 75.73 / HD95 52.29
#   X1 λ=1.0  epoch  8：val mIoU 72.74 / HD95 64.71
# λ=1.0 已使 mIoU −2.99、HD95 +12.42，且训练变慢（预测质量下降 → HD95 距离变换更贵，
# epoch 时长从 354 s 涨到 ~532 s）。趋势单调，λ=2.0 只会更差，
# 1.6 GPU 小时换一个可预测的负面结果不划算；λ=0.5 能回答"是否只是权重过大"，有诊断价值。
for lam in 0.5; do
  out="outputs/paper/X1_softiou${lam}"
  echo "[queue] === λ=${lam} → ${out} ==="
  conda run -n pytorch_2.4_gpu python -u tools/train.py $COMMON \
      --output "$out" --loss.lam_softiou="$lam" \
      > "outputs/paper/X1_softiou${lam}.log" 2>&1
  echo "[queue] λ=${lam} 退出码 $?"
  sleep 20
  # 等显存彻底回落再进下一个
  while true; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -z "$u" ] || [ "$u" -lt 1500 ] && break
    sleep 30
  done
done
echo "[queue] 全部完成"
