# 训练数据（dataset/）

训练与评测数据，按**用途**组织。数据文件不入 git（`.gitignore` 已忽略），只有本 README 进版本库。

## 目录结构

```
dataset/
├── sft/    # SFT 原始数据（喂给 build_train_data.py）
├── rl/     # RL 原始数据（喂给 build_train_data.py）
├── train/  # 运行时整合的统一训练数据（build_train_data.py 产出，分片 15K 行）
└── eval/   # 评测基准（eval-only，不参与训练）
```

## 数据清单

### SFT 原始数据（`dataset/sft/`）

| 路径 | 条数 | 大小 | 来源 | 工具 |
|---|---|---|---|---|
| `sft/agentrl_sft_3k.parquet` | 3,000 | 8.5MB | Gen-Verse/Open-AgentRL-SFT-3K | code_interpreter |
| `sft/code_sft_2k.parquet` | 2,472 | 5.0MB | 自建（结构化 tool_calls 格式） | code_interpreter |
| `sft/swe_zero/` | 318,115 | 12GB | nvidia/SWE-Zero-openhands-trajectories | execute_bash / str_replace_editor |

### RL 原始数据（`dataset/rl/`）

| 路径 | 条数 | 内容 | 判分方式 |
|---|---|---|---|
| `rl/apps_rl_all.parquet` | 5,000 | code（APPS，test_cases stdio） | 本地测试用例执行 |
| `rl/agentrl_rl_30k.parquet` | 30,128 | math 22.8K + science 3K + code 4.3K（Gen-Verse/Open-AgentRL-30K） | \boxed{} 匹配 / code_math |
| `rl/swe_gym_verified/` | 1,087 任务 | 仓库级 issue 修复（字段被 sha256 withheld，需重建） | Docker 内跑 F2P/P2P 测试 |
| `rl/swe_gym_train.parquet` | 2,438 | 上游 SWE-Gym（重建被 withheld 字段用） | — |

### 统一训练数据（`dataset/train/`，build_train_data.py 产出）

| 路径 | 条数 | 说明 |
|---|---|---|
| `train/sft/sft_*.parquet` | ~323K | code SFT + swe_zero 全量轨迹，分片 15K 行（规避 pyarrow 嵌套读限制） |
| `train/rl/rl_*.parquet` | ~36K | apps + Open-AgentRL-30K + SWE-Gym 重建，每行 `extra_info.tool_selection` 限定工具 |

### 评测基准（`dataset/eval/`，不参与训练）

| 路径 | 条数 | 来源 |
|---|---|---|
| `eval/humaneval/` | 164 | openai/openai_humaneval |
| `eval/mbpp/` | 500 | google-research-datasets/mbpp（sanitized） |
| `eval/livecodebench/` | — | Gen-Verse/Open-AgentRL-Eval |

> eval 基准**故意不参与训练**：把它们放进训练集会污染评测结果（模型在测试集上见过题）。如需强制包含，改 `data/build_train_data.py` 即可。

## 下载命令

镜像站 `hf-mirror.com`（国内可达）：

```bash
export HF_ENDPOINT=https://hf-mirror.com

# SFT 3K（函数级，3000 条）
huggingface-cli download Gen-Verse/Open-AgentRL-SFT-3K \
  full_sft_3k_shuffled_v4.parquet --local-dir dataset/sft

# RL 30K（math+science+code，30128 条）
huggingface-cli download Gen-Verse/Open-AgentRL-30K \
  Open-AgentRL-30K.parquet --local-dir dataset/rl

# SWE-Gym-Verified（仓库级任务，63MB）
huggingface-cli download Arist12/SWE-Gym-Verified \
  --include "data/*.jsonl" --local-dir dataset/rl/swe_gym_verified

# SWE-Zero（仓库级轨迹，12GB / 64 分片）
huggingface-cli download nvidia/SWE-Zero-openhands-trajectories \
  --include "data/*.parquet" --local-dir dataset/sft/swe_zero

# SWE-Gym（上游全量，SWE-Gym-Verified 重建被 withheld 字段用）
curl -sSL -o dataset/rl/swe_gym_train.parquet \
  "https://hf-mirror.com/datasets/SWE-Gym/SWE-Gym/resolve/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb/data/train-00000-of-00001.parquet"

# ── 评测（代码，eval-only；hf download 对 hf-mirror 有 metadata 兼容问题，用 curl）──
mkdir -p dataset/eval/humaneval dataset/eval/mbpp dataset/eval/livecodebench
curl -sSL -o dataset/eval/humaneval/test-00000-of-00001.parquet \
  https://hf-mirror.com/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet
curl -sSL -o dataset/eval/mbpp/test-00000-of-00001.parquet \
  https://hf-mirror.com/datasets/google-research-datasets/mbpp/resolve/main/sanitized/test-00000-of-00001.parquet
curl -sSL -o dataset/eval/livecodebench/lcb_v6_2502_2505.parquet \
  https://hf-mirror.com/datasets/Gen-Verse/Open-AgentRL-Eval/resolve/main/livecodebench-v6/lcb_v6_2502_2505.parquet
```

## 统一数据格式（build_train_data.py 输出）

### SFT（`messages` + `tools`）

两列：`messages`（多轮对话）、`tools`（该行的工具定义，code 行 1 个工具、swe 行 2 个工具）。assistant 的工具调用用结构化 `tool_calls` 表达（`apply_chat_template` 渲染成 Qwen3.5 的 XML `<tool_call>`），arguments 为标量 dict。只有 `assistant` 角色 token 参与 loss。

### RL（`prompt` + `ground_truth` + `extra_info.tool_selection`）

六列：`prompt`（system+user）、`data_source`（判分分派依据：apps/code*/math*/swe_gym）、`ability`、`reward_model`（含 `ground_truth`）、`agent_name`（swe 行 → `swe_agent` 自定义 loop，其余 → `tool_agent`）、`extra_info`（含 `tool_selection`，每行只暴露自己的工具）。隐藏测试在 `ground_truth` 里，训练时模型不可见。
