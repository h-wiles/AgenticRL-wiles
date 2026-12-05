# data/ — 数据流水线脚本

原始数据 → 训练数据的构建链路（产物在 `dataset/`，清单见 dataset/README.md）：

| 脚本 | 作用 | 输入 → 输出 |
|------|------|-------------|
| `download_data.py` | 下载原始数据 | Gen-Verse 原始 json → `data/` |
| `preprocess_codecontests.py` | 裁剪测试用例 + 补元信息 | 原始 CodeContests → stdio 格式 json |
| `build_code_rl_data.py` | 构建 code RL 训练数据 | APPS + CodeContests → `dataset/rl/` |
| `build_code_sft_data.py` | 构建/生成 code SFT 数据 | 题目 → `dataset/sft/` |
| `build_swe_sft_data.py` | swe_zero 轨迹 → SFT 格式 | `dataset/sft/swe_zero/` → `dataset/sft/swe_sft/`（分片） |
| `build_swe_rl_data.py` | SWE-Gym-Verified 重建为 RL 格式 | tasks.jsonl + SWE-Gym → `dataset/rl/swe_gym_rl.parquet` |
| `convert_sft_format.py` | 旧 markdown 格式 → 结构化 tool_calls | parquet → parquet |

## 重建 code 数据

```bash
python data/download_data.py CodeContests_train        # 原始 json（curl 直连 hf-mirror，无第三方依赖）
python data/preprocess_codecontests.py                 # 就地裁剪为 8 条测试
python data/build_code_rl_data.py --output dataset/rl/apps_rl_all.parquet
```

## 重建 SWE 数据

```bash
# SFT：swe_zero 全量 318K，默认采样 30K（输出分片，每片 15K 行——
# 实测 pyarrow 26 读 >27.8K 行的深层嵌套 parquet 会抛 NotImplementedError）
python data/build_swe_sft_data.py --max-trajectories 30000

# RL：先下载上游 SWE-Gym（重建被 withheld 字段 + sha256 校验用）
curl -sSL -o dataset/rl/swe_gym_train.parquet \
  "https://hf-mirror.com/datasets/SWE-Gym/SWE-Gym/resolve/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb/data/train-00000-of-00001.parquet"
python data/build_swe_rl_data.py
```

现有训练数据已就位，无需重建；仅当需要重新生成时按上述顺序执行。
