#!/bin/bash
set -x
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)

# ============================================================================
# 代码基准评测：HumanEval / MBPP / LiveCodeBench（pass@1，greedy）
#
# 用 vLLM 离线加载合并后的模型直接评测，无需启动训练。判分为本地子进程
# 执行（与训练判分同一套语义），不依赖任何外部评测服务。
#
# 用法：
#   1. 把 MODEL_PATH 改成 SFT 合并后 / RL 训练后的模型路径
#   2. bash recipe/eval.sh
# ============================================================================

# ==================== Paths (EDIT THIS) ====================
MODEL_PATH=/path/to/Qwen3.5-9B-sft-merged

# 三个基准都在 dataset/eval/ 下（humaneval 164 / mbpp 500 / lcb 175）
# 全部输出同时写入 log/eval_<时间戳>.log（见 recipe/run_logged.sh）
bash "$ROOT_DIR/recipe/run_logged.sh" eval -- python3 scripts/eval_code.py \
    --model "$MODEL_PATH" \
    --benchmarks humaneval,mbpp,livecodebench \
    --data-dir "$PWD/dataset/eval" \
    --tensor-parallel-size 4
