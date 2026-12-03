# 数据说明

本项目的数据分三类：**SFT 冷启动数据**、**RL 训练数据**、**评测数据**。前两者用于两阶段训练（SFT → GRPO），评测数据只用于测试，不参与训练。

## 数据分布

| 位置 | 文件 | 用途 | 规模 |
|---|---|---|---|
| `dataset/`（本目录） | `full_sft_3k_shuffled_v4.parquet` | SFT 冷启动（多轮工具调用轨迹） | 约 3K 条 |
| `data/` | `code_sft_2k.parquet` | 代码调试 SFT（自建） | 约 2K 条 |
| `data/` | `code_rl_apps_intro.parquet` | RL 训练（APPS introductory） | — |
| `data/` | `code_rl_apps_all.parquet` | RL 训练（APPS 全难度 + CodeContests） | — |

> `data/` 下的数据由 [data/build_code_sft_data.py](../data/build_code_sft_data.py) 和 [data/build_code_rl_data.py](../data/build_code_rl_data.py) 生成。

---

## 一、SFT 数据

SFT 数据教模型「写代码 → 运行 → 读报错 → 修复」的工具调用工作流，采用 verl 的 `MultiTurnSFTDataset` 格式。

### 格式

每行两列：

- `messages`（`list[dict]`）：多轮对话，角色为 `system` / `user` / `assistant` / `tool`
- `tools`（`list[dict]`）：工具定义（OpenAI function-call 格式）

**关键设计**：只有 `assistant` 角色的 token 参与 loss 计算，`tool` 返回内容和 `system`/`user` prompt 都被 mask 掉。

### 单条轨迹结构

```
system → user(题目) → assistant(分析+初版代码) →
tool(执行结果/报错) → assistant(诊断+修复) →
tool(正确输出) → assistant(最终提交)
```

### 样例

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an expert Python programmer. You have access to a code_interpreter tool that can execute Python code and return stdout/stderr. Analyze problems carefully, write code, test it using the interpreter, fix errors based on the output, and submit your final solution."
    },
    {
      "role": "user",
      "content": "实现一个函数 two_sum(nums, target)，返回两个数的下标，使它们的和等于 target。\n\n示例：\ntwo_sum([2, 7, 11, 15], 9) 应返回 [0, 1]。"
    },
    {
      "role": "assistant",
      "content": "我来分析这个问题：\n1. 用哈希表存储遍历过的数字\n2. 每次检查 target - num 是否在表中\n\n先写代码验证：\n\n```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i\n\nprint(two_sum([2, 7, 11, 15], 9))\n```\n\nLet me test this with the interpreter."
    },
    {
      "role": "tool",
      "content": "[stdout]: [0, 1]"
    },
    {
      "role": "assistant",
      "content": "测试通过。让我再检查边界情况：\n\n```python\nprint(two_sum([], 0))\nprint(two_sum([3, 3], 6))\n```\n\nLet me verify the fix."
    },
    {
      "role": "tool",
      "content": "[stdout]:\nNone\n[0, 1]"
    },
    {
      "role": "assistant",
      "content": "空数组返回 None，重复元素也能正确处理。最终解答如下：\n\n```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i\n    return None\n```"
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "code_interpreter",
        "description": "Execute Python code and return stdout/stderr. Use this to test your code, verify correctness, and debug errors before submitting your final answer.",
        "parameters": {
          "type": "object",
          "properties": {
            "code": {
              "type": "string",
              "description": "The Python code to execute."
            }
          },
          "required": ["code"]
        }
      }
    }
  ]
}
```

---

## 二、RL 训练数据

RL 数据用于 GRPO 阶段的 rollout：模型在环境中与 `code_interpreter` 工具多轮交互，最终答案用隐藏测试用例判分。

### 格式

每行六列：

| 列名 | 类型 | 说明 |
|---|---|---|
| `prompt` | `list[dict]` | 对话起点（`system` + `user`） |
| `data_source` | `str` | 数据来源（`codecontests` / `apps`） |
| `ability` | `str` | 恒为 `"code"` |
| `reward_model` | `dict` | 含 `ground_truth`（JSON 字符串，存测试用例） |
| `agent_name` | `str` | 恒为 `"tool_agent"` |
| `extra_info` | `dict` | 元信息（`index`、`task_id`） |

### 样例

```json
{
  "prompt": [
    {
      "role": "system",
      "content": "You are an expert Python programmer with access to a code_interpreter tool that can execute Python code and return stdout/stderr. Solve the following coding problem by:\n1. Analyzing the requirements\n2. Writing initial code\n3. Testing with the code_interpreter tool\n4. Fixing any errors based on the output\n5. Submitting your final solution within ```python ... ``` blocks"
    },
    {
      "role": "user",
      "content": "**Problem:**\n\n输入一个整数列表，输出列表中所有元素的和。\n\n**Instructions:**\n- Read input from stdin and write output to stdout.\n- Test your code with the code_interpreter tool before submitting.\n- Include intermediate print() statements to debug.\n- After your final verification, enclose the final code in ```python ... ``` blocks."
    }
  ],
  "data_source": "codecontests",
  "ability": "code",
  "reward_model": {
    "ground_truth": "{\"test_cases\": [{\"input\": \"5\\n1 2 3 4 5\\n\", \"expected_output\": \"15\"}], \"test_method\": \"stdio\"}"
  },
  "agent_name": "tool_agent",
  "extra_info": {
    "index": 0,
    "task_id": "codecontests_0"
  }
}
```

`ground_truth` 里的 `test_cases` 是隐藏测试用例（stdio 格式），RL 阶段模型提交的代码会跑这些用例来判分，模型在训练时**看不到**它们。

---

## 三、评测数据（eval-only，不参与训练）

| 数据集 | 用途 | 获取方式 |
|---|---|---|
| HumanEval | 代码生成评测（164 题） | 需自行下载 `HumanEval.jsonl` |
| MBPP | 代码生成评测（374 题） | 需自行下载 `mbpp.jsonl` |
| LiveCodeBench | 代码评测 | 评测脚本从 HF 下载 |
| AIME / GPQA | 数学推理评测 | 评测脚本从 HF 下载 |

HumanEval / MBPP 严格只用于评测（见 `build_code_sft_data.py` 中「HumanEval and MBPP are EVAL-ONLY」的说明）。评测脚本在 [recipe/demystify/eval/](../recipe/demystify/eval/) 下。
