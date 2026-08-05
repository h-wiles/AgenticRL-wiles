#!/bin/bash
set -x

# ============================================================================
# RL Training: GRPO + TCR on Code Agent with local subprocess sandbox.
# Optimized for 2-GPU setup.
#
# Architecture:
#   - GRPO (no Critic): ~40% VRAM savings vs PPO
#   - TCR mode (no KL): better exploration for tool-use code tasks
#   - DAPO overlong penalty: suppress blind enumeration
#   - Custom reward (recipe/code_agent/code_reward.py):
#       * Anti-hacking: penalty for <=1 tool call without passing
#       * Overlong: progressive penalty beyond 5 turns
#       * Efficiency bonus: reward quick correct solutions
# ============================================================================

export VLLM_USE_V1=1

# ==================== Paths (EDIT THESE) ====================
SFT_MODEL_PATH=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/checkpoints/code-agent-sft-lora/global_step_XXX
TRAIN_DATA=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/data/code_rl_train.parquet
VAL_DATA=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/data/code_rl_train.parquet

TOOL_CONFIG_PATH=recipe/code_agent/code_sandbox_tool_config.yaml
REWARD_PATH=recipe/code_agent/code_reward.py

# ==================== Wandb ====================
PROJECT_NAME=code-agent-evolution
EXPERIMENT_NAME=GRPO-TCR-Qwen2.5-Coder-7B-LoRA-2GPU
DEFAULT_LOCAL_DIR=/root/autodl-fs/AgentRL-wiles/AgentRL-wiles/checkpoints/$EXPERIMENT_NAME

# ==================== Algorithm: GRPO + TCR ====================
ADV_ESTIMATOR=grpo

# TCR mode: completely remove KL divergence
USE_KL_IN_REWARD=False
KL_COEF=0.0
USE_KL_LOSS=False
KL_LOSS_COEF=0.0

# Asymmetric PPO clip
CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28

# Token-mean loss aggregation
LOSS_AGG_MODE="token-mean"

# ==================== DAPO Overlong Penalty ====================
REWARD_MANAGER=dapo
ENABLE_OVERLONG_BUFFER=True
OVERLONG_BUFFER_LEN=$((1024 * 2))       # 2048-token buffer (scaled for 2-GPU)
OVERLONG_PENALTY_FACTOR=1.0

# ==================== Multi-turn Agent Settings ====================
MAX_TURNS=5
MAX_PROMPT_LENGTH=4096
MAX_RESPONSE_LENGTH=16384

# ==================== Training Hyperparameters (2-GPU) ====================
ACTOR_LR=1e-6
TRAIN_BATCH_SIZE=16
PPO_MINI_BATCH_SIZE=4
N_RESP_PER_PROMPT=4                       # 4 trajectories/problem → GRPO group
N_RESP_PER_PROMPT_VAL=8

# ==================== Performance (2-GPU) ====================
INFER_TP=2                                # vLLM tensor parallel (1 per GPU)
TRAIN_SP=2                                # Ulysses sequence parallel
OFFLOAD=True

ACTOR_MAX_TOKEN_LEN_PER_GPU=$(( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * 1 ))
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=$(( ACTOR_MAX_TOKEN_LEN_PER_GPU * 4 ))

# ==================== Save Rollouts ====================
ROLLOUT_SAVE_PATH="${DEFAULT_LOCAL_DIR}/rollout"
VAL_SAVE_PATH="${DEFAULT_LOCAL_DIR}/validation"
mkdir -p "$ROLLOUT_SAVE_PATH"
mkdir -p "$VAL_SAVE_PATH"

# ==================== Launch ====================
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$ADV_ESTIMATOR \
    algorithm.use_kl_in_reward=$USE_KL_IN_REWARD \
    algorithm.kl_ctrl.kl_coef=$KL_COEF \
    data.train_files="['$TRAIN_DATA']" \
    data.val_files="['$VAL_DATA']" \
    data.return_raw_chat=True \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.prompt_key=prompt \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    custom_reward_function.path=$REWARD_PATH \
    custom_reward_function.name=compute_score \
    actor_rollout_ref.model.path=$SFT_MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.use_kl_loss=$USE_KL_LOSS \
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
    actor_rollout_ref.actor.clip_ratio_low=$CLIP_RATIO_LOW \
    actor_rollout_ref.actor.clip_ratio_high=$CLIP_RATIO_HIGH \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE} \
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$TRAIN_SP \
    actor_rollout_ref.actor.fsdp_config.param_offload=$OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OFFLOAD \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$LOG_PROB_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$MAX_TURNS \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$MAX_TURNS \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$TOOL_CONFIG_PATH \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
    actor_rollout_ref.rollout.n=$N_RESP_PER_PROMPT \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$N_RESP_PER_PROMPT_VAL \
    reward_model.reward_manager=${REWARD_MANAGER} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=${ENABLE_OVERLONG_BUFFER} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.len=${OVERLONG_BUFFER_LEN} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${OVERLONG_PENALTY_FACTOR} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=false \
    +reward_model.reward_kwargs.max_resp_len=${MAX_RESPONSE_LENGTH} \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=2 \
    trainer.val_before_train=True \
    trainer.log_val_generations=20 \
    trainer.nnodes=1 \
    trainer.save_freq=30 \
    trainer.default_local_dir=$DEFAULT_LOCAL_DIR \
    trainer.test_freq=10 \
    trainer.total_epochs=3 \
    "$@"
