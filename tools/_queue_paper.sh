#!/bin/bash
# =============================================================================
# 论文实验队列（受控对照版）
# -----------------------------------------------------------------------------
# 修正记录（2026-10-14）：
#   旧队列用「nvidia-smi 显存 < 1500 MiB」判断上一个训练是否结束。
#   但本机是 Windows 共享 GPU，WPS / 微信 / Edge / QQ 等 GUI 应用常驻占用
#   ~3100 MiB，该阈值**永远达不到**，队列从 10:30 起死锁 30 分钟没有推进。
#   现改为直接检测 python.exe 进程是否存在。
#
#   另：所有实验统一走 tools/run_controlled.py，以 E2 基线为参照做单变量偏移。
#   原因是此前手敲命令行引入了 7 个混淆变量（含 lora.r_max 16→32），
#   导致 X1 λ=1.0 的结论作废。详见 run_controlled.py 顶部说明。
# =============================================================================
cd "/c/Users/52781/WorkBuddy/视觉分割论文/DP-SAM" || exit 1

PY="C:/Users/52781/anaconda3/envs/pytorch_2.4_gpu/python.exe"
REF="outputs/paper/E2_baseline/dpsam/run_config.json"

trainers_running() {
  # 返回 0 表示有 python 训练进程在跑
  local n
  n=$(tasklist //FI "IMAGENAME eq python.exe" //FO CSV 2>/dev/null | grep -ci "python.exe")
  [ "${n:-0}" -gt 0 ]
}

wait_idle() {
  echo "[queue] $(date +%H:%M:%S) 等待上一个训练释放 GPU ……"
  while trainers_running; do sleep 30; done
  # 进程退出后显存回落需要一点时间，再等一轮
  sleep 20
  echo "[queue] $(date +%H:%M:%S) GPU 已空闲"
}

run_one() {
  local name="$1"; shift
  local out="outputs/paper/${name}"
  echo ""
  echo "[queue] ============================================================="
  echo "[queue] $(date +%H:%M:%S) 开始 ${name}"
  echo "[queue] 偏移: $*"
  echo "[queue] ============================================================="
  "$PY" -u tools/run_controlled.py --ref "$REF" --out "$out" "$@" \
      > "outputs/paper/${name}.log" 2>&1
  echo "[queue] $(date +%H:%M:%S) ${name} 退出码 $?"
}

wait_idle

# ---- 1) SoftIoU λ=0.5（干净受控版，替换此前被污染的 X1_softiou0.5）-----------
# 用户明确要求先看这一支的结果。
run_one C_softiou0.5 --set loss.lam_softiou=0.5

# ---- 2) E2 基线复现 seed=0 --------------------------------------------------
# 无偏移，原样复现。与已有 seed=42 共同估计 seed 噪声尺度。
run_one E2_seed0 --set train.seed=0

# ---- 3) E2 基线复现 seed=1 --------------------------------------------------
# 三点（42/0/1）足以给出 mean ± sd，为所有单点比较提供显著性参照。
run_one E2_seed1 --set train.seed=1

# ---- 4) Focal α 扫描：α=0.5 -------------------------------------------------
# 动机：focal_alpha=0.25 是为极端前景稀缺设计的。实测 NEU-Seg 前景占比中位
# 9.06%（ISTD-1k 的 <0.15% 的 60 倍），α=0.25 可能过度压制易样本。
run_one X2_alpha0.5 --set loss.focal_alpha=0.5

echo ""
echo "[queue] $(date +%H:%M:%S) 队列全部完成"
