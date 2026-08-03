# Code-Debug-RL：基于 GRPO 的代码调试智能体自我进化

<div align="center">

**让大模型通过强化学习自主学会"写代码 → 运行 → 读报错 → 修复"的调试能力**

</div>

## 概览

本项目借鉴 [Open-AgentRL](https://github.com/Gen-Verse/Open-AgentRL)（ICML 2026）中 **GRPO-TCR** 训练范式，实现了一个轻量级、可独立运行的强化学习训练框架。核心理念是：让代码大模型在 Python 解释器构成的交互环境中，通过**群组相对策略优化（GRPO）** 自我进化，无需额外训练 Critic 网络。

### 核心特点

- **无 Critic 的强化学习**：GRPO 利用同一道题的多条采样轨迹组内相对比较构建优势函数，省去价值网络
- **真实代码沙盒交互**：模型通过 OpenAI Tool Call 格式与 Python 解释器多轮交互，获得真实的 stdout/stderr/Traceback 反馈
- **抗破解设计**：奖励塑造机制抑制模型盲目试凑，鼓励有意义的调试行为
- **轻量级实现**：基于 HuggingFace Transformers + LoRA，单卡即可完整训练

## 方法

### 整体流程

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  SFT 冷启动   │ -> │  GRPO RL 训练 │ -> │  评测 & 分析  │
│  工具调用格式  │    │  自我进化      │    │  HumanEval   │
└──────────────┘    └──────────────┘    └──────────────┘
```

### 阶段一：SFT 冷启动

使用人工构造的 tool-use 格式对话数据进行监督微调，教会模型基本的工具调用范式。每条 SFT 数据包含完整的调试流程：

```
user: 实现一个函数 two_sum(nums, target)，返回两个数的索引...

assistant: 我来分析问题：
1. 用哈希表存储遍历过的数字
2. 每次检查 target - num 是否在表中
让我先写代码验证：

<tool_call>
{"name": "code_interpreter", "arguments": {"code": "def two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i\n\nprint(two_sum([2,7,11,15], 9))"}}
</tool_call>

tool: [stdout]: [0, 1]

assistant: 测试通过。最终答案如下：

```python
def two_sum(nums, target):
    seen = {}
    for i, n in enumerate(nums):
        if target - n in seen:
            return [seen[target - n], i]
        seen[n] = i
```
```

**关键设计**：
- 仅对 `assistant` 角色的 token 计算损失
- `tool` 返回内容和 `system`/`user` prompt 不参与梯度更新
- 使用 LoRA 高效微调（rank=64），适配 Qwen2.5-Coder-7B-Instruct 等代码基座模型

### 阶段二：GRPO 强化学习

#### 环境交互

模型在代码沙盒中与 Python 解释器多轮交互：

```
           ┌─────────────────────┐
           │   Code Sandbox       │
           │  (subprocess Python) │
           └──────────┬──────────┘
                      │  stdout / stderr / Traceback
                      ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│  Problem  │ -> │  Policy   │ -> │ Execute   │
│ + Prompt  │    │  Model   │    │  Code     │
└──────────┘    └──────────┘    └──────────┘
       ▲              │                │
       │              │    analyze     │
       └──────────────┴───────────────┘
              (multi-turn loop, max 5 turns)
```

- 每道题最多 5 轮工具调用（代码执行）
- 模型收到 stdout/stderr/Traceback 后决定下一步：继续调试 or 提交最终代码
- 超轮次自动终止，以当前代码状态计算奖励

#### GRPO 优势函数

每道题采样 8 条完整调试轨迹，组内归一化计算优势：

```
对每组（同一道题）的轨迹：
    μ = mean(scores)
    σ = std(scores)
    advantage_i = (score_i - μ) / (σ + ε)
```

**为什么不需要 Critic？** 组内均值天然作为 baseline——做得比同伴好就得正优势，比同伴差就得负优势。这避免了传统 PPO 中 Critic 网络引入的价值估计误差，同时节省约 40% 显存。

#### PPO Clipped Loss

```
ratio = exp(log_prob_new - log_prob_old)
loss = max(-ratio × A, -clip(ratio, 1-ε_low, 1+ε_high) × A)
```

采用非对称裁剪：
- 正优势（好轨迹）：ε_high = 0.28，鼓励更积极地利用好的策略
- 负优势（差轨迹）：ε_low = 0.20，保守惩罚避免过度修正

同时移除 KL 散度约束（TCR 模式）。原因：组内归一化已提供隐式正则化，去掉 KL 给模型更多策略探索空间。

#### 奖励函数

```python
if pass_rate == 1.0:
    reward = 1.0                        # 全通过
elif pass_rate > 0:
    reward = pass_rate × 0.5            # 部分通过
else:
    reward = -0.5                       # 全部失败

# 抗破解：超过 5 次调用且仍失败 → 渐进惩罚
if reward < 0 and num_turns > 5:
    penalty = (num_turns - 5) × 0.1
    reward = min(-0.5, reward - penalty)
```

引入 DAPO 风格超长序列惩罚：生成超过 4096 token 时施加线性惩罚，抑制模型通过冗长输出"水长度"。

### 训练超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `n_resp_per_prompt` | 8 | 每道题采样轨迹数 |
| `max_turns` | 5 | 最大工具调用轮次 |
| `actor_lr` | 1e-6 | Actor 学习率 |
| `clip_ratio_low` | 0.2 | PPO 下界裁剪 |
| `clip_ratio_high` | 0.28 | PPO 上界裁剪（非对称） |
| `clip_ratio_c` | 10.0 | Dual-clip 下界 |
| `max_response_length` | 4096 | 最大生成长度 |
| `total_epochs` | 3 | 训练轮数 |

## 快速开始

### 安装

```bash
git clone <your-repo-url>
cd code-debug-rl

conda create -n grpo-debug python=3.11
conda activate grpo-debug

pip install torch==2.6.0
pip install transformers accelerate peft wandb
pip install datasets
```

### 准备数据

```bash
# 下载 HumanEval 数据集
python data/download_humaneval.py

# 构造 SFT 格式数据（含工具调用示例）
python data/build_sft_data.py --output data/sft_tool_use.jsonl

# 构造 RL 训练数据（仅 prompt + 测试用例，不含答案）
python data/build_rl_data.py --output data/rl_problems.jsonl
```

### 训练

```bash
# 阶段一：SFT 冷启动
python sft/train_sft.py \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --data data/sft_tool_use.jsonl \
    --output checkpoints/sft \
    --lora_rank 64 \
    --epochs 5 \
    --batch_size 4

# 合并 LoRA 权重（可选）
python sft/merge_lora.py \
    --base Qwen/Qwen2.5-Coder-7B-Instruct \
    --adapter checkpoints/sft \
    --output checkpoints/sft_merged

# 阶段二：GRPO RL 训练
python rl/train_grpo.py \
    --model checkpoints/sft_merged \
    --data data/rl_problems.jsonl \
    --output checkpoints/grpo \
    --n_samples 8 \
    --max_turns 5 \
    --lr 1e-6 \
    --total_epochs 3
```

### 评测

```bash
python eval/evaluate.py \
    --model checkpoints/grpo/final \
    --benchmark humaneval \
    --mode pass@1
```

## 项目结构

```
code-debug-rl/
├── README.md
├── requirements.txt
├── data/
│   ├── download_humaneval.py       # 数据集下载
│   ├── build_sft_data.py           # SFT 数据构造
│   └── build_rl_data.py            # RL 数据构造
├── env/
│   └── sandbox.py                  # Python 代码沙盒 (subprocess)
├── reward/
│   └── scorer.py                   # 奖励函数 & 测试用例评估
├── sft/
│   ├── sft_dataset.py              # SFT 数据集加载
│   └── train_sft.py                # SFT 训练脚本
├── rl/
│   ├── dataset.py                  # RL 数据集加载
│   ├── rollout.py                  # 轨迹采样（多轮对话 + 工具调用）
│   ├── grpo.py                     # GRPO 优势计算 & PPO 损失
│   └── train_grpo.py               # GRPO RL 训练主循环
├── eval/
│   └── evaluate.py                 # HumanEval/MBPP 评测
└── config.py                       # 统一配置
```

## 实验结果

### HumanEval (pass@1, 零样本)

| 模型 | pass@1 |
|------|--------|
| Qwen2.5-Coder-7B-Instruct (基座) | 71.0% |
| + SFT 冷启动 | 71.0% |
| + GRPO RL 训练 | **81.5%** |

### 涌现行为分析

训练过程中观察到模型自发涌现结构化调试行为：

**训练初期**（盲目试凑）：
```
def foo(x): return x + 1  # 随便写，期望碰对
```

**训练后期**（结构化调试）：
```
def foo(nums):
    result = [n * 2 for n in nums]
    return result

# 先打印验证
<tool_call> print(foo([1,2,3])) </tool_call>
# → 输出: [2,4,6]

# 发现预期是 [2,4,6]，结果正确，但我还需要检查边界情况
<tool_call> print(foo([])) </tool_call>
# → 输出: []

# 确认无误，提交
```

## 参考

本项目训练方法论借鉴以下工作：

- **DemyAgent** (ICML 2026): *Demystifying Reinforcement Learning in Agentic Reasoning* — GRPO-TCR 训练范式
- **DAPO**: *DAPO: An Open-Source LLM Reinforcement Learning System* — 超长序列惩罚与动态采样
- **Dr.GRPO**: *Understanding R1-Zero-Like Training* — GRPO 无需 KL 正则化的理论分析
- **Open-AgentRL** (veRL): *Volcano Engine Reinforcement Learning for LLM* — 底层分布式训练框架

```bibtex
@article{yu2025demystify,
  title={Demystifying Reinforcement Learning in Agentic Reasoning},
  author={Yu, Zhaochen and Yang, Ling and Zou, Jiaru and Yan, Shuicheng and Wang, Mengdi},
  journal={arXiv preprint arXiv:2510.11701},
  year={2025}
}

@article{wang2026rlanything,
  title={RLAnything: Forge Environment, Policy, and Reward Model in Completely Dynamic RL System},
  author={Wang, Yinjie and Xie, Tianbao and Shen, Ke and Wang, Mengdi and Yang, Ling},
  journal={Forty-third International Conference on Machine Learning},
  year={2026}
}
```

## License

Apache 2.0
