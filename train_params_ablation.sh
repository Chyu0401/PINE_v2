#!/bin/bash
# W3 ablations for NJXc:
#   1. whole              : no partition (single segment per path)
#   2. random_partition   : same #cuts as LLM, randomly placed
#   3. no_mask            : disable false-pos / false-neg masking
#
# Each run reuses the SAME hyperparameters as the main PINE run on CiteSeer
# so the ACC delta vs. the main result is a clean per-component ablation.
#
# Prereqs:
#   - Main pipeline run completed for (dataset, anchors, cuttoff) below
#     -> datasets/${dataset}/${dataset}_split_high_diversity_paths_${A}_${C}.json
#        and friends.

USE_LORA=true
MODEL_PATH="Qwen/Qwen3-Embedding-0.6B"
DEVICE="cuda"
EVAL_EPOCHS=1
MAX_LENGTH=512
ANCHORS=30
CUTTOFF=0.03
EPOCHS=2
BATCH_SIZE=4
OTHER_CHUNK_SIZE=16
SEED=42

DATASET="texas"
TEMPERATURE=0.07
LR=5e-3

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

mkdir -p "datasets/${DATASET}/ablation"

# ----- step 1: pre-generate variant data files (whole + random_partition) -----
echo "[$(date '+%F %T')] generating partition variants ..."
python ablation_w3_partition.py \
    --dataset "${DATASET}" \
    --anchors "${ANCHORS}" \
    --cuttoff "${CUTTOFF}" \
    --seed "${SEED}" \
    --variants whole random_partition

# ----- step 2: run each ablation -----
RESULTS_FILE="datasets/${DATASET}/result_ablation_w3.json"

run_one () {
    local tag=$1
    local subdir=$2          # data_subdir; empty for no_mask (uses main data)
    local extra_flag=$3      # extra training flag, e.g. --no_mask

    local config_tag="${DATASET}-ablation-${tag}-temp${TEMPERATURE}-lr${LR}"
    local out_dir="datasets/${DATASET}/checkpoints_ablation/${config_tag}"

    echo ""
    echo "===================================================="
    echo "[$(date '+%F %T')] ablation: ${tag}"
    echo "  subdir=${subdir}"
    echo "  extra=${extra_flag}"
    echo "===================================================="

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
        --device "${DEVICE}" \
        --output_dir "${out_dir}" \
        --eval_epochs "${EVAL_EPOCHS}" \
        --max_length "${MAX_LENGTH}" \
        --results_file "${RESULTS_FILE}" \
        --config_tag "${config_tag}" \
        --other_chunk_size "${OTHER_CHUNK_SIZE}" \
        --amp_dtype bf16 \
        --skip_baseline_eval \
        $( [ -n "${subdir}" ] && echo "--data_subdir ${subdir}" ) \
        ${extra_flag} \
        $( [ "${USE_LORA}" = "true" ] && echo "--use_lora --lora_r 4 --lora_alpha 8 --lora_dropout 0.1" )
}

run_one "whole" "ablation/whole" ""
# run_one "random_partition" "ablation/random_partition" ""
# run_one "no_mask"          ""                          "--no_mask"

echo ""
echo "[$(date '+%F %T')] W3 ablations done. results: ${RESULTS_FILE}"
