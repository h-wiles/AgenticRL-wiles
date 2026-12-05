#!/bin/bash
set -x

# ============================================================================
# SFT Cold-Start (SWE): LoRA fine-tune Qwen3.5-9B on SWE-Zero agent trajectories.
#
# 数据：dataset/sft/swe_sft.parquet（由 data/build_swe_sft_data.py 从
#   dataset/sft/swe_zero/ 的 OpenHands 轨迹转换而来，工具 = execute_bash +
#   str_replace_editor，结构化 tool_calls 格式，与 code SFT 同构）。
#
# verl 0.10.0 adaptations（与 code SFT 脚本一致）：
#   - `-m verl.trainer.sft_trainer`
#   - data.messages_key / data.tools_key
#   - engine.ulysses_sequence_parallel_size
#
# ⚠️ Qwen3.5 GatedDeltaNet kernel requirements:
#   - flash-linear-attention (FLA) REQUIRED when ulysses_sequence_parallel_size > 1
#   - flash-attn for the full-attention layers; causal-conv1d optional
# ============================================================================

# ==================== Paths (EDIT THESE) ====================
MODEL_PATH=Qwen/Qwen3.5-9B
# swe_sft 为分片目录（每片 15K 行，规避 pyarrow 读大嵌套 parquet 的限制）
TRAIN_FILES=$(python3 -c "import glob; print(str(sorted(glob.glob('$PWD/dataset/sft/swe_sft/*.parquet'))))")
SAVE_PATH=$PWD/checkpoints/swe-agent-sft-lora

# ==================== Experiment ====================
PROJECT_NAME=swe-agent-evolution
EXPERIMENT_NAME=qwen3.5-9b-sft-swe-lora

# ==================== Nodes ====================
NNODES=1
NPROC_PER_NODE=4

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN

torchrun \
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
    trainer.logger='["console","wandb"]' \
    trainer.total_epochs=5 \
    trainer.save_freq=200 \
    trainer.n_gpus_per_node=$NPROC_PER_NODE \
    trainer.nnodes=$NNODES \
    engine.ulysses_sequence_parallel_size=$NPROC_PER_NODE \
    model.use_remove_padding=true
