#!/usr/bin/env bash
set -euo pipefail

EPOCHS="${1:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
RUN_NAME="${RUN_NAME:-euvp_epoch${EPOCHS}_$(date +%Y%m%d_%H%M%S)}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

DATA_DIR="DataSets/EUVP"
SAVE_DIR="runs/${RUN_NAME}/saveModels"
SAMPLE_DIR="runs/${RUN_NAME}/samples"
RESULT_DIR="runs/${RUN_NAME}/results"
PRED_DIR="${RESULT_DIR}/pred"

python tools/prepare_euvp_dataset.py \
  --euvp_root "/root/shared-nvme/EUVP_Dataset-main" \
  --out_dir "$DATA_DIR"

python train.py \
  --train_path "$DATA_DIR" \
  --save_dir "$SAVE_DIR" \
  --sample_dir "$SAMPLE_DIR" \
  --epoch "$EPOCHS" \
  --batch "$BATCH_SIZE"

python test.py \
  --generator_weights "${SAVE_DIR}/generator/generator.pth" \
  --discriminator_weights "${SAVE_DIR}/discriminator/discriminator.pth" \
  --input_path "${DATA_DIR}/test/input" \
  --output_path "$PRED_DIR"

python evaluate_metrics.py \
  --pred_dir "$PRED_DIR" \
  --gt_dir "${DATA_DIR}/test/GT" \
  --out_json "${RESULT_DIR}/metrics.json" \
  --out_csv "${RESULT_DIR}/metrics.csv"

echo "Generator: ${SAVE_DIR}/generator/generator.pth"
echo "Discriminator: ${SAVE_DIR}/discriminator/discriminator.pth"
echo "Predictions: $PRED_DIR"
echo "Metrics JSON: ${RESULT_DIR}/metrics.json"
echo "Metrics CSV: ${RESULT_DIR}/metrics.csv"
