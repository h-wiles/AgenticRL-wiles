#!/bin/bash
set -x

# 4x48GB / Qwen2.5-Coder-7B / LoRA SFT
nnodes=1
nproc_per_node=4
project_name=demystify-agentic-rl
experiment_name=qwen25-coder-7b-sft-lora

DATA_ROOT=${DATA_ROOT:-$PWD}
TRAIN_DATA=${TRAIN_DATA:-$DATA_ROOT/dataset/full_sft_3k_shuffled_v4.parquet}
EVAL_DATA=${EVAL_DATA:-$TRAIN_DATA}
MODEL_PATH=${MODEL_PATH:-/path/to/your/model/Qwen/Qwen2.5-Coder-7B-Instruct}
SAVE_PATH=${SAVE_PATH:-$DATA_ROOT/checkpoint/$experiment_name}

torchrun --nnodes=$nnodes \
     --nproc_per_node=$nproc_per_node \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_DATA \
    data.val_files=$EVAL_DATA \
    data.max_length=32768 \
    data.truncation=right \
    data.train_batch_size=16 \
    data.micro_batch_size_per_gpu=2 \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.tools_key=tools \
    model.partial_pretrain=$MODEL_PATH \
    model.strategy=fsdp \
    model.lora_rank=32 \
    model.lora_alpha=32 \
    model.target_modules=all-linear \
    model.enable_gradient_checkpointing=true \
    trainer.default_local_dir=$SAVE_PATH \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.logger='["console","wandb"]' \
    trainer.total_epochs=3 \
    trainer.save_freq=100 \
    ulysses_sequence_parallel_size=4 \
    use_remove_padding=true
