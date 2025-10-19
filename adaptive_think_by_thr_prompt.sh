
models=(
    "DeepSeek-R1-Distill-Qwen-1.5B"
    # "DeepSeek-R1-Distill-Qwen-7B"
    # "DeepSeek-R1-Distill-Qwen-32B"
)
model_path=/mnt/usercache/huggingface
temperatures=(
    0.6
)
DATA_NAME="aime_25"
SPLIT="train"
# DATA_NAME="gpqa_diamond"
# SPLIT="test"
# DATA_NAME="gsm8k"
# SPLIT="test"
# DATA_NAME="math_500"
# SPLIT="test"
PROBE_TEMPLATE="fakethought"
PROBE="conf" # or "pre" "ft" "dynasor"
LOG_FILE="batch_reasoning_$PROBE_MODEL_NAME_$DATA_NAME.log"
echo "=======================================" | tee -a $LOG_FILE
for model in "${models[@]}"; do
    model_name=$(basename "$model")
    PROBE_MODEL_NAME=$model
    for temperature in "${temperatures[@]}"; do
        echo "---------------------------------------" | tee -a $LOG_FILE
        echo "  Model: $model_name" | tee -a $LOG_FILE
        echo "  Temperature: $temperature" | tee -a $LOG_FILE
        echo "  Start: $(date)" | tee -a $LOG_FILE
        save_path="./adaptive_think_results/${model_name}"
        echo "  Save path: $save_path" | tee -a $LOG_FILE
        mkdir -p "$(dirname "$save_path")"
        python -u src/adaptive_think_by_thr_prompt.py \
            --data_name "$DATA_NAME" \
            --split "$SPLIT" \
            --llm_model_name "$model_path/$model" \
            --temperature "$temperature" \
            --switch_save_path "$save_path" \
            --probe_template "$PROBE_TEMPLATE" \
            --probe_model_name "$PROBE_MODEL_NAME" \
            --probe_type "$PROBE" \
            --verification_model "$model_path/Qwen2.5-7B-Instruct"
            2>&1 | tee -a $LOG_FILE
        echo "  End: $(date)" | tee -a $LOG_FILE
        echo "---------------------------------------" | tee -a $LOG_FILE
    done
    
    echo "Model $model_name finised" | tee -a $LOG_FILE
    echo "=======================================" | tee -a $LOG_FILE
done
echo "All task finished: $LOG_FILE" | tee -a $LOG_FILE