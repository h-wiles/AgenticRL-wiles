#!/bin/bash
set -x

# ============================================================================
# SFT Cold-Start: LoRA fine-tune Qwen2.5-Coder-7B-Instruct on ~2K code
# debugging trajectories to teach the model the basic tool-calling paradigm.
#
# Key design decisions:
#   - lora_rank=64: higher rank for code-specific expressivity
#   - multiturn.enable=true: uses MultiTurnSFTDataset which auto-masks
#     tool response tokens (loss_mask=0) and only trains on assistant tokens
#   - max_length=32768: accommodates multi-turn conversations comfortably
# ============================================================================

# ==================== Paths (EDIT THESE) ====================
MODEL_PATH=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/models/Qwen2.5-Coder-7B-Instruct
TRAIN_DATA=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/data/code_sft_2k.parquet
EVAL_DATA=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/data/code_sft_2k.parquet       # can split a val set
SAVE_PATH=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/checkpoints/code-agent-sft-lora

# ==================== Experiment ====================
PROJECT_NAME=code-agent-evolution
EXPERIMENT_NAME=qwen2.5-coder-7b-sft-lora

# ==================== Nodes ====================
NNODES=1
NPROC_PER_NODE=2

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN

torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_DATA \
    data.val_files=$EVAL_DATA \
    data.max_length=16384 \
    data.truncation=right \
    data.train_batch_size=4 \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.tools_key=tools \
    data.micro_batch_size_per_gpu=2 \
    model.partial_pretrain=$MODEL_PATH \
    model.strategy=fsdp \
    model.lora_rank=32 \
    model.lora_alpha=16 \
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
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=true
