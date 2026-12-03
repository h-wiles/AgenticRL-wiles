#!/bin/bash
set -x

# ============================================================================
# SFT Cold-Start — Local WSL (1× RTX 4060 Ti 16GB)
#
# Same as recipe/code_agent/qwen2.5_coder_7b_sft.sh but with local paths
# and single-GPU config.
# ============================================================================

# ==================== Paths ====================
MODEL_PATH=/mnt/d/project/AgentRL-wiles/models/Qwen2.5-Coder-7B-Instruct
TRAIN_DATA=/mnt/d/project/AgentRL-wiles/data/code_sft_2k.parquet
EVAL_DATA=/mnt/d/project/AgentRL-wiles/data/code_sft_2k.parquet
SAVE_PATH=/mnt/d/project/AgentRL-wiles/checkpoints/code-agent-sft-lora

# ==================== Experiment ====================
PROJECT_NAME=code-agent-evolution
EXPERIMENT_NAME=qwen2.5-coder-7b-sft-lora

# ==================== Single GPU ====================
NNODES=1
NPROC_PER_NODE=1

torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_DATA \
    data.val_files=$EVAL_DATA \
    data.max_length=8192 \
    data.truncation=right \
    data.train_batch_size=1 \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.tools_key=tools \
    data.micro_batch_size_per_gpu=1 \
    model.partial_pretrain=$MODEL_PATH \
    model.strategy=fsdp \
    model.lora_rank=16 \
    model.lora_alpha=8 \
    model.target_modules=all-linear \
    model.enable_gradient_checkpointing=true \
    optim.lr=2e-4 \
    optim.warmup_steps_ratio=0.05 \
    optim.lr_scheduler=cosine \
    trainer.default_local_dir=$SAVE_PATH \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.logger='["console","wandb"]' \
    trainer.total_epochs=10 \
    trainer.save_freq=200 \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true
