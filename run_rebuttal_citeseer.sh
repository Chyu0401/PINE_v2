#!/bin/bash
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 1
#BSUB -q gpu2
#BSUB -o %J.out
#BSUB -e %J.err
#BSUB -J rb_citeseer

# ============== fill per dataset ==============
DATASET="citeseer"
ANCHORS_PER_CLASS=53          # --anchors
CUTOFF=0.01                   # --cuttoff
PROMPT_VARIANT="full"         # full | topic_k | no_list
MEASURE_EXPLAIN=1             # 1: re-run P_explain to capture its cost stats
                              # 0: reuse the data-root edge_explanations.json (num_calls only, no tokens/time)
# ==============================================

# ============== cluster paths ==============
DATA_ROOT="datasets"                       # input .pt / stage-1 paths read from, all outputs written to
INSTRUCT_MODEL="Qwen/Qwen3-4B-Instruct-2507"  # HF id; vLLM downloads to HF cache (set HF_HOME on the cluster if needed)
PY=python                                   # use cluster default; override if you need a specific env
# ==============================================

REUSE_FLAG=""
if [ "${MEASURE_EXPLAIN}" != "1" ]; then
    REUSE_EXPLAIN="${DATA_ROOT}/${DATASET}/${DATASET}_edge_explanations.json"
    [ -f "${REUSE_EXPLAIN}" ] && REUSE_FLAG="--reuse_explain_path ${REUSE_EXPLAIN}"
fi

${PY} main_stage2_rebuttal.py \
  --dataset "${DATASET}" \
  --data_root "${DATA_ROOT}" \
  --anchors "${ANCHORS_PER_CLASS}" \
  --cuttoff "${CUTOFF}" \
  --prompt_variant "${PROMPT_VARIANT}" \
  --instruct_model_name "${INSTRUCT_MODEL}" \
  ${REUSE_FLAG}

# per-run stats:  ${DATA_ROOT}/${DATASET}/rebuttal/${PROMPT_VARIANT}/llm_stats_<num_anchors>_${CUTOFF}.json
# aggregated:     ${DATA_ROOT}/rebuttal_llm_costs.json
