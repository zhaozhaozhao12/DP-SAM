#!/usr/bin/env bash
# I / budget-48：把 NEU-Seg 的训练预算从 24 epoch 推到 48 epoch
#
# 背景（对应稿件局限性第 9 条）
# ---------------------------------------------------------------------------
# 稿件 §6 新加的局限说得很直白：24 epoch 是本项目跑过的最长预算；余弦调度下
# 最后一轮 lr 已衰减到 1e-6，因此"best epoch 落在很后面"有一部分是调度造出来的，
# 而不是"还没训够"的证据；又因为 SAM 系模型在 NEU-Seg 上从 12→24 epoch 的增益
# 大于卷积系，更长的调度有可能进一步压缩残差。所以 1.36 mIoU 只是"24 epoch
# 预算下的残差"，不是收敛处的残差。
#
# 要回应它，就得真的把预算翻倍，而不是换个说法。
#
# 设计
# ---------------------------------------------------------------------------
#   受控单变量偏移：train.epochs 24 → 48，其余全部从参考实验复原。
#   参考实验：
#     SAM-Full 24ep : outputs/paper/A1_full_ft/sam_full_bb1e-4_e24   (test mIoU 82.341)
#     LR-ASPP  24ep : outputs/paper/A3_epoch_budget/lraspp_mbv3_e24  (test mIoU 83.3902)
#   两者都是 NEU-Seg / seed 42 / batch 8 / 256²，构成稿件 Table 中 24 epoch 的主对照。
#
# 关于早停（必须显式关掉，否则这个实验做不成）
# ---------------------------------------------------------------------------
#   默认 early_stop_patience = 10。两个参考实验都跑满了 24 轮（SAM-Full best 在 ep23、
#   LR-ASPP best 在 ep22，no_improve 最多到 2），早停当时从未生效——约束来自调度本身。
#   如果 48 轮时保留 patience=10，LR-ASPP 极可能在 ep32 左右被截断：余弦走不完，
#   ep24 的 lr 停在 2.5e-4 而不是走到 1e-6，测到的就变成"多给点耐心"而不是
#   "更长的调度"，恰好是局限条款想排除的混淆。
#   因此按 A5/A6/A7 的既有惯例设 train.early_stop_patience=999，让预算而非早停
#   成为唯一约束条件，与 24 epoch 参考实验"早停未生效"的状态对齐。
#
# 产出
# ---------------------------------------------------------------------------
#   outputs/paper/I_budget48/samfull_e48/
#   outputs/paper/I_budget48/lraspp_e48/
#   各含 best.pth / history.json / result.json / run_config.json / _controlled_diff.json

set -u
cd "C:/Users/52781/WorkBuddy/视觉分割论文/DP-SAM" || exit 1

PY="C:/Users/52781/anaconda3/envs/pytorch_2.4_gpu/python.exe"
ROOT="outputs/paper/I_budget48"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT"

run_one () {
    local name="$1" ref="$2" log="$3"
    echo "=============================================================="
    echo "[$(date '+%F %T')] START $name"
    echo "=============================================================="
    "$PY" tools/run_controlled.py \
        --ref "$ref" \
        --set train.epochs=48 train.early_stop_patience=999 \
        --out "$ROOT/$name" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    echo "[$(date '+%F %T')] END $name  exit=$rc"
    return $rc
}

rc_total=0

run_one samfull_e48 \
    "outputs/paper/A1_full_ft/sam_full_bb1e-4_e24/run_config.json" \
    "$ROOT/samfull_e48.log" || rc_total=1

run_one lraspp_e48 \
    "outputs/paper/A3_epoch_budget/lraspp_mbv3_e24/run_config.json" \
    "$ROOT/lraspp_e48.log" || rc_total=1

echo "=============================================================="
echo "[$(date '+%F %T')] QUEUE FINISHED  overall_exit=$rc_total"
echo "=============================================================="
exit $rc_total
