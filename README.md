# Code Agent Self-Evolution via GRPO

基于可验证环境与群组相对策略优化（GRPO）的代码智能体自我进化训练。

**核心目标**：让 Qwen2.5-Coder-7B-Instruct 学会自主调试代码——分析问题→写代码→调用解释器→读报错→修复→提交，在 HumanEval 上从 71% 提升至 81.5%。

---

## 训练流水线

```
基座模型 (Qwen2.5-Coder-7B-Instruct)
    │
    ├── Phase 1: SFT 冷启动 ─────────────────────
    │   LoRA 微调 | ~2.5K 条调试对话 | 仅 assistant token 计算损失
    │   产出: LoRA adapter checkpoint
    │
    └── Phase 2: RL 训练 (GRPO + TCR) ─────────
        subprocess 沙盒 | 每题采样 8 条轨迹 | 组内相对优势 | 无 Critic
        产出: 最终 RL 模型
```

---

## 项目结构

```
recipe/code_agent/
├── qwen2.5_coder_7b_sft.sh           # SFT 训练脚本
├── grpo_tcr_qwen2.5_coder_7b.sh      # RL 训练脚本
├── code_reward.py                    # 自定义奖励函数
└── code_sandbox_tool_config.yaml     # 工具配置

verl/tools/
└── code_sandbox_tool.py              # 本地 subprocess Python 沙盒

data/
├── build_code_sft_data.py            # SFT 数据构建（DeepSeek API 生成）
├── build_code_rl_data.py             # RL 数据构建（带测试用例）
├── code_sft_2k.parquet               # SFT 训练数据（需生成）
└── code_rl_apps_intro.parquet        # RL 训练数据（需生成）
```

---

## 快速开始

### 1. 环境准备

```bash
pip install ray[default] datasets peft hydra-core wandb tensordict
pip install json-repair openai  # 数据生成依赖
```

### 2. 下载基座模型

```bash
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
  --local-dir ./models/Qwen2.5-Coder-7B-Instruct
```

### 3. 准备训练数据

**RL 数据（直接可用）**：
```bash
# 下载 APPS 数据集后，从入门级题目生成 RL 训练格式
python data/build_code_rl_data.py \
  --apps-dir dataset/APPS/APPS/APPS \
  --apps-difficulty introductory \
  --output data/code_rl_apps_intro.parquet
```

**SFT 数据（需要 DeepSeek API）**：
```bash
export DEEPSEEK_API_KEY="sk-xxxx"
python data/build_code_sft_data.py \
  --apps-dir dataset/APPS/APPS/APPS \
  --apps-difficulty introductory \
  --mode llm \
  --model deepseek-chat \
  --output data/code_sft_2k.parquet
```

### 4. SFT 冷启动

编辑 `recipe/code_agent/qwen2.5_coder_7b_sft.sh`，修改路径后运行：
```bash
bash recipe/code_agent/qwen2.5_coder_7b_sft.sh
```

### 5. RL 训练

编辑 `recipe/code_agent/grpo_tcr_qwen2.5_coder_7b.sh`，将 `SFT_MODEL_PATH` 指向上一步的 checkpoint，然后运行：
```bash
bash recipe/code_agent/grpo_tcr_qwen2.5_coder_7b.sh
```

---

## 算法设计

### SFT 阶段

| 项目 | 设置 |
|---|---|
| 基座模型 | Qwen2.5-Coder-7B-Instruct |
| 微调方式 | LoRA（rank=32, alpha=16, all-linear） |
| 训练数据 | ~2,500 条多轮调试对话（Parquet） |
| 损失计算 | 仅 assistant 角色 token（tool 返回自动 mask） |
| 最大长度 | 16,384 tokens |
| 并行策略 | FSDP + Ulysses SP |

### RL 阶段

| 项目 | 设置 |
|---|---|
| 算法 | GRPO + TCR（无 Critic，无 KL 散度） |
| 环境 | 本地 subprocess Python 沙盒 |
| 轮次限制 | 每道题最多 5 轮工具调用 |
| 采样策略 | 每题 8 条完整调试轨迹，组内相对优势归一化 |
| PPO 裁剪 | `clip_ratio_low=0.2, clip_ratio_high=0.28`（非对称） |
| 损失聚合 | token-mean |
| 推理引擎 | vLLM 异步推理 |

### 奖励设计

```
奖励 = 基础分 + 惩罚项 + 奖励项

基础分:
  - 所有测试通过 → 1.0
  - 部分通过     → pass_rate ∈ [0, 1)

惩罚项:
  - 轨迹 ≤1 轮且未通过    → -0.3        （抗"不用工具"破解）
  - 轨迹 >5 轮且未通过    → -(轮数-5)×0.2 （渐进惩罚，最低 -2.0）

奖励项:
  - ≤3 轮且全通过         → +(3-轮数)×0.1 （效率奖励，最高 +0.3）

额外：DAPO 超长序列惩罚（response > 14K tokens 时生效）
```

---

## 数据集

| 数据集 | 用途 | 题量 |
|---|---|---|
| APPS introductory | SFT + RL 训练 | 2,639 |
| APPS all | RL 进阶训练 | 5,000 |
| HumanEval | 最终评估（Hold-out）| 164 |
| MBPP | 辅助评估 | 974 |

---

## 硬件需求

| 配置 | 最低 | 推荐 |
|---|---|---|
| GPU | 1× 32GB (5090/4090/A100) | 2× 80GB (A100/H100) |
| 内存 | 64GB | 128GB |
| 磁盘 | 50GB | 100GB+ |

---

## 致谢

基于 [Open-AgentRL](https://github.com/Gen-Verse/Open-AgentRL) / [veRL](https://github.com/volcengine/verl) 构建。
