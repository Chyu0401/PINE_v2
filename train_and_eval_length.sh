#!/bin/bash
# One-shot: train PINE on CiteSeer (single 80G card), then run length-stratified ACC.
# Total wall time ~3h:  ~2.5h training + ~15 min eval.

set -e
cd "$(dirname "$0")"

# ============== hyperparams (= train_params.sh) ==============
DATASET="citeseer"
MODEL_PATH="Qwen/Qwen3-Embedding-0.6B"
ANCHORS=53
CUTTOFF=0.01
EPOCHS=5
BATCH_SIZE=14
OTHER_CHUNK_SIZE=16
MAX_LENGTH=2000
SEED=42
TEMPERATURE=0.1
LR=2e-6
LORA_R=4
LORA_ALPHA=8
LORA_DROPOUT=0.1
EVAL_EPOCHS=1
# =============================================================

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

CONFIG_TAG="${DATASET}-temp${TEMPERATURE}-lr${LR}"
OUT_DIR="datasets/${DATASET}/checkpoints/${CONFIG_TAG}"
RESULTS_FILE="datasets/${DATASET}/result_train_then_length.json"
FINAL_CKPT="${OUT_DIR}/final"

LOG_DIR="logs/length_eval"
mkdir -p "${LOG_DIR}"
mkdir -p "datasets/${DATASET}"

# ----- step 1: train -----
echo "[$(date '+%F %T')] >>> step 1: training (log: ${LOG_DIR}/train.log)"
python contrastive_train_single.py \
    --dataset "${DATASET}" \
    --anchors "${ANCHORS}" \
    --cuttoff "${CUTTOFF}" \
    --seed "${SEED}" \
    --batch_size "${BATCH_SIZE}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --temperature "${TEMPERATURE}" \
    --model_path "${MODEL_PATH}" \
    --device "cuda" \
    --output_dir "${OUT_DIR}" \
    --eval_epochs "${EVAL_EPOCHS}" \
    --max_length "${MAX_LENGTH}" \
    --results_file "${RESULTS_FILE}" \
    --config_tag "${CONFIG_TAG}" \
    --other_chunk_size "${OTHER_CHUNK_SIZE}" \
    --amp_dtype bf16 \
    --skip_baseline_eval \
    --use_lora --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" --lora_dropout "${LORA_DROPOUT}" \
    2>&1 | tee "${LOG_DIR}/train.log"

# ----- check checkpoint -----
if [ ! -d "${FINAL_CKPT}" ]; then
    echo "[$(date '+%F %T')] FATAL: final checkpoint missing at ${FINAL_CKPT}"
    exit 1
fi
echo "[$(date '+%F %T')]     train done, checkpoint: ${FINAL_CKPT}"

# ----- step 2: length-stratified eval -----
echo ""
echo "[$(date '+%F %T')] >>> step 2: length-stratified eval (log: ${LOG_DIR}/length_eval.log)"
python evaluate_length_stratified.py \
    --dataset "${DATASET}" \
    --checkpoint "${FINAL_CKPT}" \
    --model_path "${MODEL_PATH}" \
    --max_length "${MAX_LENGTH}" \
    --batch_size "${BATCH_SIZE}" \
    --seed "${SEED}" \
    --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" --lora_dropout "${LORA_DROPOUT}" \
    --save_json "datasets/${DATASET}/length_stratified.json" \
    2>&1 | tee "${LOG_DIR}/length_eval.log"

echo ""
echo "[$(date '+%F %T')] done."
echo "  train  log:  ${LOG_DIR}/train.log"
echo "  eval   log:  ${LOG_DIR}/length_eval.log"
echo "  metrics:     datasets/${DATASET}/length_stratified.json"
