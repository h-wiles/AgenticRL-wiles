#!/bin/bash
# 本地密钥（.env 已 gitignore；在 set -x 之前加载，避免变量被打进日志）
[ -f "$(dirname "$0")/../.env" ] && . "$(dirname "$0")/../.env"
set -x
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)

# ============================================================================
# RL Training: GRPO + TCR on Qwen3.5-9B with ALL training data (unified).
#
# 数据：dataset/train/rl/ 分片（运行时由 data/build_train_data.py 整合）：
#   - apps_rl_all（code, 5K）        → code_interpreter 工具，test_cases 判分
#   - agentrl_rl_30k（math 22.8K + science 3K + code 4.3K）
#                                    → code_interpreter 工具，boxed/code_math 判分
#   - swe_gym_verified（仓库级 1,083）→ execute_bash + str_replace_editor，
#                                      Docker 容器内 swe-bench 语义判分
#   每行通过 extra_info.tool_selection 只暴露自己的工具；swe 行经自定义
#   SweAgentLoop（agent_name 路由）获得任务元信息与容器生命周期管理。
#
# 前置要求：
#   - 训练节点有 Docker（swe 行的 rollout 容器与判分容器）
#   - Qwen3.5 GatedDeltaNet：flash-linear-attention (FLA) 必需（SP>1），flash-attn 必需
#
# 流程：SFT LoRA -> merge_lora.py 合并 -> 本脚本全量微调
# ============================================================================

export VLLM_USE_V1=1
export PYTHONPATH=$PWD:${PYTHONPATH:-}

# 本次运行统一日志文件：数据整合 + 训练的输出都写进同一份 log/
RUN_LOG="$ROOT_DIR/log/$(basename "$0" .sh)_$(date +%F_%H%M%S).log"

# 运行时整合数据（幂等）
LOG_FILE="$RUN_LOG" bash "$ROOT_DIR/recipe/run_logged.sh" data-build -- python3 data/build_train_data.py --stage rl

# ==================== Paths (EDIT THESE) ====================
SFT_MODEL_PATH=/path/to/Qwen3.5-9B-sft-merged
TRAIN_FILES=$(python3 -c "import glob; print(str(sorted(glob.glob('$PWD/dataset/train/rl/*.parquet'))))")

FUNCTION_TOOL_PATH=scripts/function_tools.py
TOOL_CONFIG_PATH=scripts/swe_tool_config.yaml
AGENT_LOOP_CONFIG_PATH=scripts/swe_agent_loop.yaml
REWARD_PATH=scripts/reward.py

# ==================== Wandb ====================
PROJECT_NAME=agentrl-evolution
EXPERIMENT_NAME=GRPO-TCR-Qwen3.5-9B-full-4x48G
DEFAULT_LOCAL_DIR=$PWD/checkpoints/$EXPERIMENT_NAME

# ==================== Algorithm: GRPO + TCR ====================
ADV_ESTIMATOR=grpo
USE_KL_IN_REWARD=False
KL_COEF=0.0
USE_KL_LOSS=False
KL_LOSS_COEF=0.0
CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28
LOSS_AGG_MODE="token-mean"

# ==================== DAPO Overlong Penalty ====================
REWARD_MANAGER=dapo
ENABLE_OVERLONG_BUFFER=True
OVERLONG_BUFFER_LEN=2048
OVERLONG_PENALTY_FACTOR=1.0

# ==================== Multi-turn Agent Settings ====================
MAX_TURNS=15                                 # swe 轨迹长；code/math 行自然提前结束
MAX_PROMPT_LENGTH=8192                       # swe 问题描述可达 ~4K token
MAX_RESPONSE_LENGTH=24576

# ==================== Training Hyperparameters (4x48GB, full FT) ====================
ACTOR_LR=1e-6
TRAIN_BATCH_SIZE=32                          # 长轨迹，batch 调小
PPO_MINI_BATCH_SIZE=8
N_RESP_PER_PROMPT=8
N_RESP_PER_PROMPT_VAL=8

# ==================== Performance (4x48GB) ====================
INFER_TP=4
TRAIN_SP=4
OFFLOAD=True

ACTOR_MAX_TOKEN_LEN_PER_GPU=$(( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * 1 ))
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=$(( ACTOR_MAX_TOKEN_LEN_PER_GPU * 4 ))

# ==================== Save Rollouts ====================
ROLLOUT_SAVE_PATH="${DEFAULT_LOCAL_DIR}/rollout"
VAL_SAVE_PATH="${DEFAULT_LOCAL_DIR}/validation"
mkdir -p "$ROLLOUT_SAVE_PATH"
mkdir -p "$VAL_SAVE_PATH"

# ==================== Launch ====================
# 全部输出同时写入 $RUN_LOG（见 recipe/run_logged.sh）
LOG_FILE="$RUN_LOG" bash "$ROOT_DIR/recipe/run_logged.sh" grpo -- python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$ADV_ESTIMATOR \
    algorithm.use_kl_in_reward=$USE_KL_IN_REWARD \
    algorithm.kl_ctrl.kl_coef=$KL_COEF \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$TRAIN_FILES" \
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
    actor_rollout_ref.model.lora_rank=0 \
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
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=$TRAIN_SP \
    actor_rollout_ref.actor.fsdp_config.param_offload=$OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OFFLOAD \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$LOG_PROB_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$AGENT_LOOP_CONFIG_PATH \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$MAX_TURNS \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$MAX_TURNS \
    actor_rollout_ref.rollout.multi_turn.function_tool_path=$FUNCTION_TOOL_PATH \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$TOOL_CONFIG_PATH \
    actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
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
    trainer.logger='["console","swanlab"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=4 \
    trainer.val_before_train=True \
    trainer.log_val_generations=20 \
    trainer.nnodes=1 \
    trainer.save_freq=30 \
    trainer.default_local_dir=$DEFAULT_LOCAL_DIR \
    trainer.test_freq=10 \
    trainer.total_epochs=3 \
    "$@"
