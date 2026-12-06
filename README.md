# AgentRL-wiles：代码智能体自我进化（SFT + GRPO-RL）

<div align="center">

**让大模型通过强化学习自主学会"写代码 → 运行 → 读报错 → 修复"的调试能力**

</div>

## 概览

本项目基于 [verl](https://github.com/verl-project/verl)（0.10.0）与 [Open-AgentRL](https://github.com/Gen-Verse/Open-AgentRL) 的 **GRPO-TCR** 训练范式，实现代码智能体的两阶段自我进化。核心理念是：让代码大模型（Qwen3.5-9B）在 Python 解释器构成的交互环境中，通过**群组相对策略优化（GRPO）** 自我进化，无需额外训练 Critic 网络。

### 核心特点

- **无 Critic 的强化学习**：GRPO 利用同一道题的多条采样轨迹组内相对比较构建优势函数，省去价值网络
- **真实代码沙盒交互**：模型通过 XML 工具调用（`qwen3_coder`）与 Python 解释器多轮交互，获得真实的 stdout/stderr/Traceback 反馈
- **抗破解设计**：奖励塑造机制抑制模型盲目试凑，鼓励有意义的调试行为
- **两阶段训练**：SFT 用 LoRA 冷启动工具调用范式，RL 用全量微调自我进化（4×48GB）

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
<function=code_interpreter</function>
<parameter=code>def two_sum(nums, target):
    seen = {}
    for i, n in enumerate(nums):
        if target - n in seen:
            return [seen[target - n], i]
        seen[n] = i

print(two_sum([2,7,11,15], 9))</parameter>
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
- 使用 LoRA 高效微调（rank=64），适配 Qwen3.5-9B 等代码基座模型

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
| `max_response_length` | 16384 | 最大生成长度 |
| `total_epochs` | 3 | 训练轮数 |

## 快速开始

### 安装

verl 依赖较重的 GPU 栈（vLLM、Flash-Attn 等），建议在 4×48GB GPU 机上安装：

```bash
git clone <your-repo-url> && cd <repo>

# 建议 python 3.10+ / CUDA 12.x；先装 torch，再装 verl + vllm
pip install -r requirements.txt
pip install -e .[vllm]      # 或按需 verl[sglang]
```

> **Qwen3.5 GatedDeltaNet 特别注意**（已验证 verl 0.10.0 源码）：
> - `flash-linear-attention`（FLA）**必需**——`ulysses_sequence_parallel_size>1` 时 verl 会把 `cp_context` 传给 GDN 内核，transformers 的纯 torch 内核不支持该参数（会抛 `NotImplementedError`）
> - `flash-attn` 必需（full-attention 层用）；`causal-conv1d` 可选（加速）
> - 若不想装 FLA，可把脚本里 `ulysses_sequence_parallel_size` 改为 `1`（更慢但纯 torch 可跑）

> 国内网络用镜像源：`HF_ENDPOINT=https://hf-mirror.com`，pypi 用清华/阿里镜像（见 `dataset/README.md`）。

### 准备模型

```bash
# 下载 Qwen3.5-9B 到 models/Qwen3.5-9B/（约 18.4GB，断点续传，hf-mirror 镜像）
bash recipe/download_qwen3.5_9b.sh
```

脚本里 `MODEL_PATH` 默认写 `Qwen/Qwen3.5-9B`（走 HF cache）；也可改成本地路径 `models/Qwen3.5-9B`。

### 准备数据

```bash
# 运行时整合：把 dataset/ 中全部训练数据（code SFT + swe_zero + apps +
# Open-AgentRL-30K + SWE-Gym）合并为统一格式到 dataset/train/（幂等）
python3 data/build_train_data.py --stage all
```

- **SFT 统一数据**（~32 万条）：code_sft_2k + agentrl_sft_3k + swe_zero 全量 OpenHands 轨迹，均为结构化 tool_calls 格式，每行自带 tools 工具集
- **RL 统一数据**（~3.6 万题）：apps（code 5K）+ Open-AgentRL-30K（math 22.8K + science 3K + code 4.3K）+ SWE-Gym-Verified（仓库级 1,083 题，sha256 校验重建），每行经 `extra_info.tool_selection` 只暴露自己的工具
- 训练脚本启动时会自动调用该整合脚本（输出未过期则秒过）；`dataset/eval/` 是评测基准（HumanEval/MBPP/LiveCodeBench），**不参与训练**——训练它们会让评测失去意义

### 训练

```bash
# 阶段一：SFT 冷启动（LoRA，Qwen3.5-9B，verl 0.10.0，全部数据）
bash recipe/qwen3.5_9b_sft.sh

# 合并 LoRA 权重（RL 阶段用全量微调，需先合并）
python scripts/merge_lora.py \
    --base Qwen/Qwen3.5-9B \
    --adapter checkpoints/code-agent-sft-lora \
    --output checkpoints/sft-merged

# 阶段二：GRPO RL 训练（全量微调，code + math + SWE 混合数据）
# 前提：训练节点有 Docker（SWE 任务的 rollout 容器与判分容器）
bash recipe/grpo_tcr_qwen3.5_9b.sh
```

RL 混合判分（[recipe/reward.py](recipe/reward.py) 按 data_source 分派）：code → 本地测试用例执行（含反破解/超长惩罚）；math/science → `\boxed{}` 严格匹配；SWE → Docker 容器内按 swe-bench 语义跑 F2P/P2P 测试。GRPO 组内归一化天然兼容不同任务的奖励尺度。

### 评测

```bash
# 见 recipe/demystify/eval/ 下的评测脚本（需先改 model_path / 数据路径）
```

### 日志

日志是全自动的：直接运行 recipe 脚本即可，无需额外操作。脚本开头 `source recipe/log_common.sh` 之后，整份脚本（数据整合 + 训练/评测全过程）的 stdout/stderr 会同时输出到控制台并追加写入 `log/<脚本名>.log`：

```bash
bash recipe/qwen3.5_9b_sft.sh        # 控制台输出 + log/qwen3.5_9b_sft.log（追加）
bash recipe/grpo_tcr_qwen3.5_9b.sh   # 控制台输出 + log/grpo_tcr_qwen3.5_9b.log（追加）
bash recipe/eval.sh                  # 控制台输出 + log/eval.log（追加）
```

- 多次运行**累加**到同一个文件；每次运行有分隔头（时间、脚本、cwd、Python/venv、git 提交与未提交改动、GPU）和分隔尾（退出码、耗时）
- 数据整合（`build_train_data.py`）、训练/评测的完整输出（含 `set -x` 回显、Python 日志、报错堆栈）都在同一份日志里
- Ray 的 worker 日志另见 `log/<脚本名>.ray_logs`
- 新增训练脚本只需在开头加一行 `source "$(dirname "$0")/log_common.sh"`，自动获得同样能力
- 自定义：`LOG_DIR=/path` 改日志目录；`LOG_TIMESTAMPED=1` 改为每次运行单独文件

## 项目结构

```
├── verl/                    # verl 0.10.0 框架（已升级 + 恢复 livecodebench 评测）
├── recipe/                  # 运行脚本（训练/评测/日志包装/工具下载）
│   ├── qwen3.5_9b_sft.sh          # SFT（LoRA，全部数据，verl sft_trainer）
│   ├── grpo_tcr_qwen3.5_9b.sh     # RL（GRPO+TCR，全量微调，code+math+SWE 混合）
│   ├── eval.sh                    # 代码基准评测（HumanEval/MBPP/LiveCodeBench）
│   ├── log_common.sh              # 日志公共库：source 后整份脚本输出自动双写 log/
│   ├── download_qwen3.5_9b.sh     # 下载 Qwen3.5-9B 权重（hf-mirror，断点续传）
│   ├── install_vllm_sglang_mcore.sh # vLLM/SGLang/Megatron 依赖安装
│   └── setup_claude_code.sh       # Claude Code 环境配置
├── scripts/                 # Python 工具（merge_lora / reward / tools / eval_code 等）
├── log/                     # 运行日志（训练/推理，不入 git；<脚本名>.log 累加追加）
├── data/                    # 数据脚本（build_train_data.py 运行时整合全部数据）
├── dataset/                 # 原始训练/评测数据（sft/ rl/ eval/ train/，不入 git）
├── docs/                    # 文档
└── docker/                  # 容器
```

## 实验结果

### HumanEval (pass@1, 零样本)

待 Qwen3.5-9B 训练完成后实测。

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
<tool_call>
<function=code_interpreter</function>
<parameter=code>print(foo([1,2,3]))</parameter>
</tool_call>
# → 输出: [2,4,6]

# 检查边界情况
<tool_call>
<function=code_interpreter</function>
<parameter=code>print(foo([]))</parameter>
</tool_call>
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
