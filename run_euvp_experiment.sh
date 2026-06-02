#!/usr/bin/env bash
set -euo pipefail

EPOCHS="${1:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
PATCH_SIZE="${PATCH_SIZE:-256}"
THREADS="${THREADS:-4}"
RUN_NAME="${RUN_NAME:-euvp_epoch${EPOCHS}_$(date +%Y%m%d_%H%M%S)}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

DATA_DIR="data/euvp"
WEIGHT_DIR="weights_euvp/${RUN_NAME}/"
RESULT_DIR="results/${RUN_NAME}"
PRED_DIR="${RESULT_DIR}/pred"
METRIC_JSON="${RESULT_DIR}/metrics.json"
METRIC_CSV="${RESULT_DIR}/metrics.csv"

python prepare_euvp_dataset.py \
  --euvp_root "/root/shared-nvme/EUVP_Dataset-main" \
  --out_dir "$DATA_DIR"

python Train.py \
  --data_dir "${DATA_DIR}/" \
  --data_train_dataset "input/" \
  --label_train_dataset "GT/" \
  --save_folder "$WEIGHT_DIR" \
  --nEpochs "$EPOCHS" \
  --snapshots "$EPOCHS" \
  --batchSize "$BATCH_SIZE" \
  --patch_size "$PATCH_SIZE" \
  --threads "$THREADS"

MODEL_PATH="${WEIGHT_DIR}epoch_${EPOCHS}.pth"

python test.py \
  --input_dir "${DATA_DIR}/test_input" \
  --output "$RESULT_DIR" \
  --reference_out "pred" \
  --model "$MODEL_PATH" \
  --threads "$THREADS"

python evaluate_uieb_metrics.py \
  --pred_dir "$PRED_DIR" \
  --gt_dir "${DATA_DIR}/test_GT" \
  --out_json "$METRIC_JSON" \
  --out_csv "$METRIC_CSV"

echo "Model: $MODEL_PATH"
echo "Predictions: $PRED_DIR"
echo "Metrics JSON: $METRIC_JSON"
echo "Metrics CSV: $METRIC_CSV"
