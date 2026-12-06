#!/bin/bash
# 本地密钥（.env 已 gitignore；在 set -x 之前加载，避免变量被打进日志）
[ -f "$(dirname "$0")/../.env" ] && . "$(dirname "$0")/../.env"
set -x
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)

# ============================================================================
# SFT Cold-Start: LoRA fine-tune Qwen3.5-9B on ALL training data (unified).
#
# 数据：dataset/train/sft/ 分片（运行时由 data/build_train_data.py 整合：
#   code_sft_2k + agentrl_sft_3k + swe_zero 全量 OpenHands 轨迹，
#   统一为结构化 tool_calls 格式，每行携带自己的 tools 工具集）。
#
# verl 0.10.0 adaptations:
#   - `-m verl.trainer.sft_trainer`
#   - data.messages_key / data.tools_key
#   - engine.ulysses_sequence_parallel_size
#
# ⚠️ Qwen3.5 GatedDeltaNet kernel requirements:
#   - flash-linear-attention (FLA) REQUIRED when ulysses_sequence_parallel_size > 1
#   - flash-attn for the full-attention layers; causal-conv1d optional
# ============================================================================

# 本次运行统一日志文件：数据整合 + 训练的输出都写进同一份 log/
RUN_LOG="$ROOT_DIR/log/$(basename "$0" .sh)_$(date +%F_%H%M%S).log"

# 运行时整合数据（幂等：已构建且未过期时秒过）
LOG_FILE="$RUN_LOG" bash "$ROOT_DIR/recipe/run_logged.sh" data-build -- python3 data/build_train_data.py --stage sft

# ==================== Paths (EDIT THESE) ====================
MODEL_PATH=Qwen/Qwen3.5-9B
TRAIN_FILES=$(python3 -c "import glob; print(str(sorted(glob.glob('$PWD/dataset/train/sft/*.parquet'))))")
SAVE_PATH=$PWD/checkpoints/code-agent-sft-lora

# ==================== Experiment ====================
PROJECT_NAME=agentrl-evolution
EXPERIMENT_NAME=qwen3.5-9b-sft-lora

# ==================== Nodes ====================
NNODES=1
NPROC_PER_NODE=4

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN

# 全部输出同时写入 $RUN_LOG（见 recipe/run_logged.sh）
LOG_FILE="$RUN_LOG" bash "$ROOT_DIR/recipe/run_logged.sh" sft -- torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    -m verl.trainer.sft_trainer \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$TRAIN_FILES" \
    data.max_length=32768 \
    data.truncation=right \
    data.train_batch_size=16 \
    data.messages_key=messages \
    data.tools_key=tools \
    data.micro_batch_size_per_gpu=2 \
    model.path=$MODEL_PATH \
    model.lora_rank=64 \
    model.lora_alpha=32 \
    model.target_modules=all-linear \
    model.enable_gradient_checkpointing=true \
    optim.lr=2e-4 \
    optim.lr_warmup_steps_ratio=0.05 \
    optim.lr_scheduler_type=cosine \
    trainer.default_local_dir=$SAVE_PATH \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.logger='["console","swanlab"]' \
    trainer.total_epochs=3 \
    trainer.save_freq=200 \
    trainer.n_gpus_per_node=$NPROC_PER_NODE \
    trainer.nnodes=$NNODES \
    engine.ulysses_sequence_parallel_size=$NPROC_PER_NODE \
    model.use_remove_padding=true
