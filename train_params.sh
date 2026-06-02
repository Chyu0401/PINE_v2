#!/bin/bash
# Single-GPU launch (1x A100-80G). Switched from DeepSpeed (2x40G) to plain PyTorch.

USE_LORA=true
MODEL_PATH="Qwen/Qwen3-Embedding-0.6B"
DEVICE="cuda"
EVAL_EPOCHS=1
MAX_LENGTH=2000
ANCHORS=53
CUTTOFF=0.01
EPOCHS=5
BATCH_SIZE=4            # 80G fits this comfortably; raise if memory allows
OTHER_CHUNK_SIZE=16      # was 8 in 2x40G; bump on 80G to speed up no-grad encoding
SEED=42
SKIP=true

datasets=("citeseer")
temperatures=(0.1)
lrs=(2e-6)

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

for dataset in "${datasets[@]}"; do
    mkdir -p "datasets/${dataset}"
    for temperature in "${temperatures[@]}"; do
        for lr in "${lrs[@]}"; do
            echo "开始训练: dataset=$dataset, temp=$temperature, lr=$lr"
            echo "=========================================="

            config_tag="${dataset}-temp${temperature}-lr${lr}"
            config_output_dir="datasets/${dataset}/checkpoints/${config_tag}"

            RESULTS_FILE="datasets/${dataset}/result.json"

            python contrastive_train.py \
                --dataset $dataset \
                --anchors $ANCHORS \
                --cuttoff $CUTTOFF \
                --seed $SEED \
                --batch_size $BATCH_SIZE \
                --epochs $EPOCHS \
                --lr $lr \
                --temperature $temperature \
                --model_path $MODEL_PATH \
                --device $DEVICE \
                --output_dir $config_output_dir \
                --eval_epochs $EVAL_EPOCHS \
                --max_length $MAX_LENGTH \
                --results_file $RESULTS_FILE \
                --config_tag $config_tag \
                --other_chunk_size $OTHER_CHUNK_SIZE \
                --amp_dtype bf16 \
                --skip_baseline_eval \
                $(if [ "$USE_LORA" = "true" ]; then echo "--use_lora --lora_r 4 --lora_alpha 8 --lora_dropout 0.1"; fi)

            echo "配置训练完成: $config_tag"
            echo ""
        done
    done
done

echo "所有配置训练完成"
