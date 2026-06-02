#!/bin/bash
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 1
#BSUB -q gpu
#BSUB -o %J.out
#BSUB -e %J.err
#BSUB -J stage1_cora

DATASET="cora"
ANCHORS_PER_CLASS=20          # --anchors
CUTOFF=0.005              # --cuttoff

/data/home/xmju/miniconda3/envs/CoT-Contrast/bin/python main_stage1.py \
  --dataset "${DATASET}" \
  --anchors "${ANCHORS_PER_CLASS}" \
  --cuttoff "${CUTOFF}" 