#!/usr/bin/env bash
# PTv2：ScanNet val 约 1/10（最多 10 场景）→ 测试 → 3D 可视化 + 报告
# 结果与日志均在：~/pointv3/runs/ptv2_val_sub10/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/runs/ptv2_val_sub10"
LOG="${OUT}/ptv2_val_sub10.log"
CFG="${ROOT}/Pointcept/configs/scannet/semseg-pt-v2m2-0-base.py"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pointcept
export CUDA_HOME="${CONDA_PREFIX}"
export PATH="${CONDA_PREFIX}/bin:${PATH}"

mkdir -p "$OUT"

echo "==== PTv2 val 子集：准备 val_sub10（约 1/10，最多 10 场景）===="
python "${ROOT}/scripts/make_val_sub10_split.py" "${ROOT}/data/scannet_processed"

mkdir -p "${ROOT}/Pointcept/data"
ln -sfn "${ROOT}/data/scannet_processed" "${ROOT}/Pointcept/data/scannet"

WEIGHT=""
for w in \
  "${ROOT}/models/ptv2/scannet-semseg-pt-v2m2-0-base/model/model_best.pth" \
  "${ROOT}/models/ptv2/scannet-semseg-pt-v2m2-0-base/model/model_last.pth"; do
  if [[ -f "$w" ]]; then WEIGHT="$w"; break; fi
done

if [[ -z "$WEIGHT" ]]; then
  echo "FAILED: 未找到 PTv2 权重。请将 checkpoint 放在例如：" >&2
  echo "  ${ROOT}/models/ptv2/scannet-semseg-pt-v2m2-0-base/model/model_best.pth" >&2
  exit 1
fi
echo "使用权重: $WEIGHT"

echo "==== 运行 tools/test.py（PTv2 · val_sub10）===="
cd "${ROOT}/Pointcept"
export PYTHONPATH=./
python tools/test.py \
  --config-file "$CFG" \
  --num-gpus 1 \
  --options \
    save_path="${OUT}" \
    weight="${WEIGHT}" \
    data.test.split=val_sub10 \
    num_worker=4 \
  2>&1 | tee "$LOG"

echo "==== 可视化 + 报告 ===="
pip install -q matplotlib
python "${ROOT}/scripts/make_sub10_vis_and_report.py" \
  --data-subdir val_sub10 \
  --run-dir runs/ptv2_val_sub10 \
  --report-name PTV2_VAL_SUB10_REPORT.md \
  --log-name ptv2_val_sub10.log \
  --report-title "PTv2 ScanNet val 子集可视化报告" \
  --subset-desc "val 子集（约 1/10，最多 10 个场景）"

cat > "${OUT}/README.txt" <<EOF
PTv2 ScanNet val 子集（约 1/10，最多 10 场景）输出目录
- 测试日志: ptv2_val_sub10.log
- 配置快照: config.py
- 预测: result/*.npy
- 三维可视化: vis/*_pred_3d.png
- 类别色带: vis/class_color_legend_tab20.png
- 报告: PTV2_VAL_SUB10_REPORT.md
权重: ${WEIGHT}
EOF

echo "完成。目录: ${OUT}"
echo "报告: ${OUT}/PTV2_VAL_SUB10_REPORT.md"
