#!/bin/bash
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 1
#BSUB -q gpu2
#BSUB -o %J.out
#BSUB -e %J.err
#BSUB -J stage2_cora

DATASET="cora"
# ANCHORS_PER_CLASS=20          # --anchors
# CUTOFF=0.01                   # --cuttoff

/data/home/xmju/miniconda3/envs/CoT-Contrast/bin/python sa_main_stage2.py \
  --dataset "${DATASET}" 
  # --anchors "${ANCHORS_PER_CLASS}" \
  # --cuttoff "${CUTOFF}" 