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
| `rl/swe_gym_verified/` | 1,087 任务（重建后 1,083 条入训） | 仓库级 issue 修复（字段被 sha256 withheld，需重建） | Docker 内跑 F2P/P2P 测试 |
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
| `eval/mbpp/` | 257 | google-research-datasets/mbpp（sanitized/test split） |
| `eval/livecodebench/` | 175 | Gen-Verse/Open-AgentRL-Eval（`LiveCodeBench_v6`） |

> eval 基准**故意不参与训练**：把它们放进训练集会污染评测结果（模型在测试集上见过题）。如需强制包含，改 `data/build_train_data.py` 即可。

## 下载命令

镜像站 `hf-mirror.com`（国内可达）。HuggingFace CLI 用 **`hf`**（`huggingface_hub>=1.0`；旧版叫 `huggingface-cli`），下载数据集必须带 `--repo-type dataset`。

**注意三点**（否则 `build_train_data.py` 会找不到文件）：
1. 上游仓库里的文件名/子目录与本地期望路径不同，下载后要按下方命令 **`mv` 改名/展平**；
2. 所有命令都固定了 `--revision`（commit sha），保证换机重下时数据完全一致；
3. `hf` 会在 `--local-dir` 下生成 `.cache/huggingface/` 元数据目录，不影响构建，可忽略。

数据总占用约 **22GB**（原始 ~12.3GB + `train/` 构建产物 ~9GB），建议预留 ≥30GB。

```bash
export HF_ENDPOINT=https://hf-mirror.com

# SFT 3K（函数级，3000 条）；上游文件名 full_sft_3k_shuffled_v4.parquet，需改名
hf download Gen-Verse/Open-AgentRL-SFT-3K \
  full_sft_3k_shuffled_v4.parquet --repo-type dataset \
  --revision 29f7c779329730068f425ef9995f50440ff9a3f2 --local-dir dataset/sft
mv dataset/sft/full_sft_3k_shuffled_v4.parquet dataset/sft/agentrl_sft_3k.parquet

# RL 30K（math+science+code，30128 条）；上游文件名 Open-AgentRL-30K.parquet，需改名
hf download Gen-Verse/Open-AgentRL-30K \
  Open-AgentRL-30K.parquet --repo-type dataset \
  --revision 660eca7324319cd69a57738228a5e8e336f3bb40 --local-dir dataset/rl
mv dataset/rl/Open-AgentRL-30K.parquet dataset/rl/agentrl_rl_30k.parquet

# SWE-Gym-Verified（仓库级任务，63MB）；上游文件在 data/ 子目录，需展平到顶层
hf download Arist12/SWE-Gym-Verified --repo-type dataset \
  --revision faf31c3d3b9147909304983cee0392645ff90518 \
  --include "data/*.jsonl" --local-dir dataset/rl/swe_gym_verified
mv dataset/rl/swe_gym_verified/data/*.jsonl dataset/rl/swe_gym_verified/
rmdir dataset/rl/swe_gym_verified/data

# SWE-Zero（仓库级轨迹，12GB / 64 分片）；上游文件在 data/ 子目录，需展平到顶层
hf download nvidia/SWE-Zero-openhands-trajectories --repo-type dataset \
  --revision 7b3cd106d00f60918e722d33a1d74bc67072a7ea \
  --include "data/*.parquet" --local-dir dataset/sft/swe_zero
mv dataset/sft/swe_zero/data/*.parquet dataset/sft/swe_zero/
rmdir dataset/sft/swe_zero/data

# SWE-Gym（上游全量，SWE-Gym-Verified 重建被 withheld 字段用）
curl -sSL -o dataset/rl/swe_gym_train.parquet \
  "https://hf-mirror.com/datasets/SWE-Gym/SWE-Gym/resolve/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb/data/train-00000-of-00001.parquet"

# ── 评测（代码，eval-only；hf download 对 hf-mirror 有 metadata 兼容问题，用 curl）──
mkdir -p dataset/eval/humaneval dataset/eval/mbpp dataset/eval/livecodebench
curl -sSL -o dataset/eval/humaneval/test-00000-of-00001.parquet \
  https://hf-mirror.com/datasets/openai/openai_humaneval/resolve/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval/test-00000-of-00001.parquet
curl -sSL -o dataset/eval/mbpp/test-00000-of-00001.parquet \
  https://hf-mirror.com/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized/test-00000-of-00001.parquet
curl -sSL -o dataset/eval/livecodebench/lcb_v6_2502_2505.parquet \
  https://hf-mirror.com/datasets/Gen-Verse/Open-AgentRL-Eval/resolve/077b7dc22a73114216fa1a814a21ca31258573f6/livecodebench-v6/lcb_v6_2502_2505.parquet
```

两个文件**没有公开下载源**，随数据盘分发（仓库不含生成脚本）：`sft/code_sft_2k.parquet`（自建 2,472 条）和 `rl/apps_rl_all.parquet`（APPS 5,000 题，test_cases stdio 格式）。换机时需从旧盘复制或在旧环境中重新生成。

## 统一数据格式（build_train_data.py 输出）

### SFT（`messages` + `tools`）

两列：`messages`（多轮对话）、`tools`（该行的工具定义，code 行 1 个工具、swe 行 2 个工具）。assistant 的工具调用用结构化 `tool_calls` 表达（`apply_chat_template` 渲染成 Qwen3.5 的 XML `<tool_call>`），arguments 为标量 dict。只有 `assistant` 角色 token 参与 loss。

### RL（`prompt` + `ground_truth` + `extra_info.tool_selection`）

六列：`prompt`（system+user）、`data_source`（判分分派依据：apps/code*/math*/swe_gym）、`ability`、`reward_model`（含 `ground_truth`）、`agent_name`（swe 行 → `swe_agent` 自定义 loop，其余 → `tool_agent`）、`extra_info`（含 `tool_selection`，每行只暴露自己的工具）。隐藏测试在 `ground_truth` 里，训练时模型不可见。

## 运行注意事项

- `build_train_data.py` 使用相对路径，必须在 **repo 根目录**执行（训练脚本启动时会自动调用）。
- 幂等判断基于 mtime：`train/` 比输入新时跳过；改动 `code_sft_2k`、`agentrl_sft_3k`、apps/30K/SWE-Gym 后会重建。注意 `swe_zero/*.parquet` 在脚本里以 glob 字符串传入、不参与 mtime 比较，替换其分片后需 `--force`。
- 首次构建 SFT 约十几分钟，之后秒过；构建产物 `train/` 不入 git。

## 许可证

| 数据 | 许可证 |
|---|---|
| `sft/swe_zero/`（nvidia/SWE-Zero-openhands-trajectories） | CC-BY-4.0 |
| `rl/swe_gym_verified/`（Arist12/SWE-Gym-Verified） | Apache-2.0 |
| `rl/swe_gym_train.parquet`（SWE-Gym/SWE-Gym） | MIT |
| `eval/humaneval/`（openai/openai_humaneval） | MIT |
| `eval/mbpp/`（google-research-datasets/mbpp） | CC-BY-4.0 |
| `sft/agentrl_sft_3k.parquet`、`rl/agentrl_rl_30k.parquet`、`eval/livecodebench/`（Gen-Verse/*） | 上游未标注 |
| `sft/code_sft_2k.parquet`、`rl/apps_rl_all.parquet` | 无公开下载源，随数据盘分发 |
