#!/usr/bin/env bash
# PTv3：仅训练 5 个 iter（max_train_iters）；关闭 Flash、小 patch；日志写入 runs/ptv3_smoke_train/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${CONDA_PREFIX:-/home/triplef/miniconda3/envs/pointcept}/bin/python"
if [[ ! -x "$PY" ]]; then PY="$(command -v python3)"; fi
export CUDA_HOME="${CONDA_PREFIX:-$(dirname "$(dirname "$PY")")}"
export PATH="$(dirname "$PY"):$PATH"
cd "${ROOT}/Pointcept"
export PYTHONPATH=./
mkdir -p "${ROOT}/runs/ptv3_smoke_train"
ln -sfn "${ROOT}/data/scannet_processed" "${ROOT}/Pointcept/data/scannet"

"$PY" tools/train.py \
  --config-file configs/scannet/semseg-pt-v3m1-0-smoke.py \
  --num-gpus 1 \
  --options save_path="${ROOT}/runs/ptv3_smoke_train" num_worker=4 \
  2>&1 | tee "${ROOT}/runs/ptv3_smoke_train/console.log"
