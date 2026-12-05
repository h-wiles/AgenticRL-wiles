#!/bin/bash
set -x

# ============================================================================
# SFT Cold-Start: LoRA fine-tune Qwen3.5-9B on code tool-use trajectories.
#
# verl 0.10.0 adaptations vs. the old fsdp_sft_trainer script:
#   - `-m verl.trainer.fsdp_sft_trainer` -> `-m verl.trainer.sft_trainer`
#   - model.partial_pretrain -> model.path
#   - model.strategy=fsdp      -> removed (default engine@engine: fsdp)
#   - data.multiturn.enable/messages_key/tools_key -> data.messages_key / data.tools_key
#   - optim.warmup_steps_ratio -> optim.lr_warmup_steps_ratio
#   - optim.lr_scheduler       -> optim.lr_scheduler_type
#   - ulysses_sequence_parallel_size -> engine.ulysses_sequence_parallel_size
#   - use_remove_padding       -> model.use_remove_padding
#
# 数据格式说明：
#   Qwen3.5 的 XML 工具调用由 chat template 从结构化 tool_calls 字段渲染。
#   dataset/sft/ 下的 code_sft_2k.parquet（已转换）和 agentrl_sft_3k.parquet（官方）
#   均为结构化 tool_calls 格式，可直接使用。
#
# ⚠️ Qwen3.5 GatedDeltaNet kernel requirements (verified against verl 0.10.0):
#   - flash-linear-attention (FLA) is REQUIRED when engine.ulysses_sequence_parallel_size > 1
#     (transformers' pure-torch GDN kernel lacks cp_context support -> NotImplementedError)
#   - flash-attn for the full-attention layers; causal-conv1d optional (faster conv1d)
# ============================================================================

# ==================== Paths (EDIT THESE) ====================
MODEL_PATH=Qwen/Qwen3.5-9B
TRAIN_DATA=$PWD/dataset/sft/code_sft_2k.parquet
EVAL_DATA=$PWD/dataset/sft/code_sft_2k.parquet
SAVE_PATH=$PWD/checkpoints/code-agent-sft-lora

# ==================== Experiment ====================
PROJECT_NAME=code-agent-evolution
EXPERIMENT_NAME=qwen3.5-9b-sft-lora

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
    data.train_files=$TRAIN_DATA \
    data.val_files=$EVAL_DATA \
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
    trainer.total_epochs=10 \
    trainer.save_freq=200 \
    trainer.n_gpus_per_node=$NPROC_PER_NODE \
    trainer.nnodes=$NNODES \
    engine.ulysses_sequence_parallel_size=$NPROC_PER_NODE \
    model.use_remove_padding=true
