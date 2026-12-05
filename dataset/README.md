# 训练数据（dataset/）

代码 agent 训练与评测数据，按**训练阶段**隔离组织。数据文件不入 git（`.gitignore` 已忽略），只有本 README 进版本库。

## 目录结构

```
dataset/
├── sft/    # SFT 冷启动数据
├── rl/     # RL（GRPO）训练数据
└── eval/   # 评测数据（eval-only，不参与训练）
```

原则：**数据归 `dataset/`，脚本归 `data/`**。命名规范 `来源_阶段_规模`。

## 数据清单

### SFT 冷启动（`dataset/sft/`）

| 文件 | 条数 | 大小 | 来源 | 工具 |
|---|---|---|---|---|
| `dataset/sft/agentrl_sft_3k.parquet` | 3,000 | 8.5MB | Gen-Verse/Open-AgentRL-SFT-3K | code_interpreter |
| `dataset/sft/code_sft_2k.parquet` | 2,472 | 5.0MB | 自建（`data/build_code_sft_data.py`） | code_interpreter |
| `dataset/sft/swe_zero/` | 318,115 | 12GB | nvidia/SWE-Zero-openhands-trajectories（OpenHands 轨迹） | bash / edit |
| `dataset/sft/swe_sft/` | 29,952 | 840MB | 自建（`data/build_swe_sft_data.py` 从 swe_zero 转换，2 分片） | execute_bash / str_replace_editor |

### RL 训练（`dataset/rl/`）

| 文件 | 条数 | 大小 | 来源 | 工具 |
|---|---|---|---|---|
| `dataset/rl/agentrl_rl_30k.parquet` | 30,128 | 175MB | Gen-Verse/Open-AgentRL-30K | code_interpreter |
| `dataset/rl/apps_rl_all.parquet` | 5,000 | 22.7MB | 自建（APPS 全难度 + CodeContests） | code_interpreter |
| `dataset/rl/swe_gym_verified/` | 1,087 任务 | 63MB | Arist12/SWE-Gym-Verified | 仓库级任务 |
| `dataset/rl/swe_gym_train.parquet` | 2,438 | — | SWE-Gym/SWE-Gym（上游，重建被 withheld 字段用） | — |
| `dataset/rl/swe_gym_rl.parquet` | 1,083 | — | 自建（`data/build_swe_rl_data.py` 重建 + sha256 校验） | execute_bash / str_replace_editor |

### 评测（`dataset/eval/`）

| 文件 | 条数 | 大小 | 来源 |
|---|---|---|---|
| `dataset/eval/humaneval/test-00000-of-00001.parquet` | 164 | 84KB | openai/openai_humaneval |
| `dataset/eval/mbpp/test-00000-of-00001.parquet` | 500 | 60KB | google-research-datasets/mbpp（sanitized） |
| `dataset/eval/livecodebench/lcb_v6_2502_2505.parquet` | — | 120KB | Gen-Verse/Open-AgentRL-Eval |

评测脚本见 `recipe/demystify/eval/`（需先改 `model_path` / 数据路径）。

## 下载命令

镜像站 `hf-mirror.com`（国内可达）：

```bash
export HF_ENDPOINT=https://hf-mirror.com

# SFT 3K（函数级，3000 条）
huggingface-cli download Gen-Verse/Open-AgentRL-SFT-3K \
  full_sft_3k_shuffled_v4.parquet --local-dir dataset/sft

# RL 30K（函数级，30128 条）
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

## 数据格式

### SFT 数据（`messages` + `tools`）

两列：`messages`（多轮对话，角色 `system`/`user`/`assistant`/`tool`）、`tools`（工具定义）。assistant 的工具调用用结构化 `tool_calls` 字段表达（`apply_chat_template` 会渲染成 Qwen3.5 的 XML `<tool_call>`）。只有 `assistant` 角色 token 参与 loss，`tool` 返回内容被 mask。

单条轨迹：`system → user(题目) → assistant(分析 + tool_call) → tool(报错) → assistant(诊断 + tool_call) → tool(正确输出) → assistant(最终提交)`

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert Python programmer. You have access to a code_interpreter tool..."},
    {"role": "user", "content": "实现一个函数 two_sum(nums, target)，返回两个数的下标，使它们的和等于 target。"},
    {
      "role": "assistant",
      "content": "我来分析这个问题：用哈希表存储遍历过的数字，每次检查 target - num 是否在表中。",
      "tool_calls": [
        {"type": "function", "function": {"name": "code_interpreter", "arguments": "{\"code\": \"def two_sum(nums, target):\\n    seen = {}\\n    for i, n in enumerate(nums):\\n        if target - n in seen:\\n            return [seen[target - n], i]\\n        seen[n] = i\\nprint(two_sum([2,7,11,15], 9))\"}"}}
      ]
    },
    {"role": "tool", "content": "[stdout]: [0, 1]"},
    {"role": "assistant", "content": "测试通过，最终解答：\n\n```python\ndef two_sum(nums, target): ...\n```"}
  ],
  "tools": [
    {"type": "function", "function": {"name": "code_interpreter", "description": "Execute Python code...", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}
  ]
}
```

> `code_sft_2k.parquet`（自建）已用 `data/convert_sft_format.py` 从旧的隐式 markdown 转成结构化 `tool_calls`；`agentrl_sft_3k.parquet`（Open-AgentRL 官方）本来就是结构化 `tool_calls`。两者格式一致。

### RL 数据（`prompt` + `ground_truth` 隐藏测试）

自建 RL 数据（`apps_rl_*`）六列：`prompt`（`system`+`user`）、`data_source`、`ability`（恒 `"code"`）、`reward_model`（含 `ground_truth`）、`agent_name`（恒 `"tool_agent"`）、`extra_info`。

```json
{
  "prompt": [
    {"role": "system", "content": "You are an expert Python programmer with access to a code_interpreter tool..."},
    {"role": "user", "content": "**Problem:**\n\n输入一个整数列表，输出所有元素的和。\n\n**Instructions:**\n- Read input from stdin and write output to stdout..."}
  ],
  "data_source": "codecontests",
  "ability": "code",
  "reward_model": {"ground_truth": "{\"test_cases\": [{\"input\": \"5\\n1 2 3 4 5\\n\", \"expected_output\": \"15\"}], \"test_method\": \"stdio\"}"},
  "agent_name": "tool_agent",
  "extra_info": {"index": 0, "task_id": "codecontests_0"}
}
```

`ground_truth` 里的 `test_cases` 是隐藏测试用例，RL 阶段模型提交的代码跑这些用例判分，训练时模型**看不到**。Open-AgentRL-30K（`agentrl_rl_30k`）为扁平结构（`data_source`/`content`/`role`/`ability`/`ground_truth`/`index`），语义相同。
