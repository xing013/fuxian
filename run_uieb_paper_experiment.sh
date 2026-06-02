#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:-uieb_paper_$(date +%Y%m%d_%H%M%S)}"
ROOT="/root/shared-nvme/CA-Net"
RUN_DIR="${ROOT}/runs/${RUN_ID}"
WEIGHT_DIR="${RUN_DIR}/weights"
RESULT_DIR="${RUN_DIR}/results"
METRIC_DIR="${RUN_DIR}/metrics"
LOG_DIR="${RUN_DIR}/logs"

mkdir -p "${WEIGHT_DIR}" "${RESULT_DIR}" "${METRIC_DIR}" "${LOG_DIR}"

cd "${ROOT}"

python Train.py \
  --device cuda:0 \
  --gpu_mode True \
  --batchSize 16 \
  --nEpochs 2000 \
  --snapshots 100 \
  --data_dir "${ROOT}/data/uieb_paper/train" \
  --label_train_dataset GT/ \
  --data_train_dataset IN/ \
  --patch_size 256 \
  --save_folder "${WEIGHT_DIR}/" \
  --threads 4 \
  > "${LOG_DIR}/train.log" 2>&1

python test.py \
  --device cuda:0 \
  --gpu_mode True \
  --input_dir "${ROOT}/data/uieb_paper/test/IN" \
  --output "${RESULT_DIR}" \
  --reference_out uieb_test90 \
  --model "${WEIGHT_DIR}/epoch_2000.pth" \
  --threads 4 \
  > "${LOG_DIR}/test.log" 2>&1

python evaluate_uieb_metrics.py \
  --pred_dir "${RESULT_DIR}/uieb_test90" \
  --gt_dir "${ROOT}/data/uieb_paper/test/GT" \
  --out_json "${METRIC_DIR}/summary.json" \
  --out_csv "${METRIC_DIR}/per_image.csv" \
  > "${LOG_DIR}/metrics.log" 2>&1

cat "${METRIC_DIR}/summary.json"
