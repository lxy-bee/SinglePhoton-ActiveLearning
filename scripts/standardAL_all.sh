#!/bin/bash
# scripts/run_predict.sh

export PYTHONPATH="$PYTHONPATH:$(pwd)"

# 实验配置
declare -a STRATEGIES=("random" "coreset" "badge")
CLASSIFIER_TYPE="Linear"
CLASSIFIER_DIMS="512,512,11"
DATA_ROOT="./data/SPD_real/test"
OUTPUT_ROOT="./predictions"

# 遍历所有策略
for strategy in "${STRATEGIES[@]}"; do
    echo "============================================================"
    echo "Processing $strategy strategy..."
    
    # 检查点路径验证
    CHECKPOINT_PATH="/root/autodl-tmp/AL_SPI-main/res/updated2/SPD_real/SPD_real_${strategy}_exp2_training_strategy2/checkpoint_100_.pth.tar"
    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo "Error: Checkpoint not found at $CHECKPOINT_PATH"
        exit 1
    fi

    # 执行预测
    python predict2.py \
        --checkpoint_path "$CHECKPOINT_PATH" \
        --data_path "$DATA_ROOT" \
        --output_path "${OUTPUT_ROOT}/${strategy}_results.npz" \
        --classifier_type "$CLASSIFIER_TYPE" \
        --classifier_dim "$CLASSIFIER_DIMS" \
        --network "res18" \
        --batch_size 64 \
        --num_workers 8 \
        --random_single 2
    
    echo "[SUCCESS] $strategy prediction completed"
done

echo "All predictions saved to $OUTPUT_ROOT"