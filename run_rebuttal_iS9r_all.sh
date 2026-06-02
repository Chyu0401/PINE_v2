#!/bin/bash
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 1
#BSUB -q gpu2
#BSUB -o %J.out
#BSUB -e %J.err
#BSUB -J rb_iS9r

# iS9r W2 controls (P_seg label-leakage defense):
#   topic_k  : replace class names with [Topic 1 ... K]
#   no_list  : drop the label-list sentence entirely
#
# For each variant, we run:
#   step (1)  LLM preprocessing  (main_stage2_rebuttal.py)
#   step (2)  contrastive training (contrastive_train_single.py)
# Both reuse the main-pipeline edge_explanations.json (P_explain prompt does
# NOT depend on the class list, so re-running it would be a waste).
#
# Single A100, sequential. Logs per (variant, step) under logs/iS9r/.

set -u
cd "$(dirname "$0")"

# ============== shared config (match train_params.sh) ==============
DATASET="citeseer"
ANCHORS_PER_CLASS=53
CUTTOFF=0.01

# training
MODEL_PATH="Qwen/Qwen3-Embedding-0.6B"
MAX_LENGTH=2000
EPOCHS=2
BATCH_SIZE=4
OTHER_CHUNK_SIZE=16
SEED=42
TEMPERATURE=0.1
LR=2e-6
USE_LORA=true

# LLM preprocessing
INSTRUCT_MODEL="Qwen/Qwen3-4B-Instruct-2507"
REUSE_EXPLAIN="datasets/${DATASET}/${DATASET}_edge_explanations.json"

VARIANTS=("topic_k" "no_list")
LOG_DIR="logs/iS9r"
mkdir -p "${LOG_DIR}"
RESULTS_FILE="datasets/${DATASET}/result_iS9r.json"
mkdir -p "datasets/${DATASET}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

OK=()
FAIL=()

REUSE_FLAG=""
[ -f "${REUSE_EXPLAIN}" ] && REUSE_FLAG="--reuse_explain_path ${REUSE_EXPLAIN}"

for variant in "${VARIANTS[@]}"; do
    tag="${DATASET}_${variant}"
    config_tag="${DATASET}-iS9r-${variant}-temp${TEMPERATURE}-lr${LR}"

    # ---------------- step 1: LLM preprocessing ----------------
    step1_log="${LOG_DIR}/${tag}_step1_llm.log"
    echo "[$(date '+%F %T')] >>> ${variant} step1 LLM   (log: ${step1_log})"

    python main_stage2_rebuttal.py \
        --dataset "${DATASET}" \
        --data_root "datasets" \
        --anchors "${ANCHORS_PER_CLASS}" \
        --cuttoff "${CUTTOFF}" \
        --prompt_variant "${variant}" \
        --instruct_model_name "${INSTRUCT_MODEL}" \
        ${REUSE_FLAG} \
        >"${step1_log}" 2>&1

    if [ $? -ne 0 ]; then
        FAIL+=("${tag}/step1")
        echo "[$(date '+%F %T')]     FAIL ${tag}/step1 -- tail of log:"
        tail -n 20 "${step1_log}" | sed 's/^/      | /'
        continue
    fi
    echo "[$(date '+%F %T')]     OK   ${tag}/step1"

    # ---------------- step 2: training ----------------
    step2_log="${LOG_DIR}/${tag}_step2_train.log"
    out_dir="datasets/${DATASET}/checkpoints_iS9r/${config_tag}"
    echo "[$(date '+%F %T')] >>> ${variant} step2 train (log: ${step2_log})"

    python contrastive_train_single.py \
        --dataset "${DATASET}" \
        --anchors "${ANCHORS_PER_CLASS}" \
        --cuttoff "${CUTTOFF}" \
        --seed "${SEED}" \
        --batch_size "${BATCH_SIZE}" \
        --epochs "${EPOCHS}" \
        --lr "${LR}" \
        --temperature "${TEMPERATURE}" \
        --model_path "${MODEL_PATH}" \
        --device "cuda" \
        --output_dir "${out_dir}" \
        --eval_epochs 1 \
        --max_length "${MAX_LENGTH}" \
        --results_file "${RESULTS_FILE}" \
        --config_tag "${config_tag}" \
        --other_chunk_size "${OTHER_CHUNK_SIZE}" \
        --amp_dtype bf16 \
        --skip_baseline_eval \
        --data_subdir "rebuttal/${variant}" \
        $( [ "${USE_LORA}" = "true" ] && echo "--use_lora --lora_r 4 --lora_alpha 8 --lora_dropout 0.1" ) \
        >"${step2_log}" 2>&1

    if [ $? -ne 0 ]; then
        FAIL+=("${tag}/step2")
        echo "[$(date '+%F %T')]     FAIL ${tag}/step2 -- tail of log:"
        tail -n 20 "${step2_log}" | sed 's/^/      | /'
        continue
    fi
    OK+=("${tag}")
    echo "[$(date '+%F %T')]     OK   ${tag}/step2"
done

echo
echo "==================== summary ===================="
echo "OK   (${#OK[@]}): ${OK[*]:-none}"
echo "FAIL (${#FAIL[@]}): ${FAIL[*]:-none}"
echo "results: ${RESULTS_FILE}"
echo "================================================="

[ ${#FAIL[@]} -eq 0 ]
