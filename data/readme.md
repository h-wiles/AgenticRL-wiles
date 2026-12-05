# data/ — 数据流水线脚本

原始数据 → 训练数据的构建链路（产物在 `dataset/`，清单见 dataset/README.md）：

| 脚本 | 作用 | 输入 → 输出 |
|------|------|-------------|
| `download_data.py` | 下载原始数据 | Gen-Verse 原始 json → `data/` |
| `preprocess_codecontests.py` | 裁剪测试用例 + 补元信息 | 原始 CodeContests → stdio 格式 json |
| `build_code_rl_data.py` | 构建 RL 训练数据 | APPS + CodeContests → `dataset/rl/` |
| `build_code_sft_data.py` | 构建/生成 SFT 冷启动数据 | 题目 → `dataset/sft/` |
| `convert_sft_format.py` | 旧 markdown 格式 → 结构化 tool_calls | parquet → parquet |

## 重建 RL 数据

```bash
python data/download_data.py CodeContests_train        # 原始 json（curl 直连 hf-mirror，无第三方依赖）
python data/preprocess_codecontests.py                 # 就地裁剪为 8 条测试
python data/build_code_rl_data.py --output dataset/rl/apps_rl_all.parquet
```

现有训练数据已就位，无需重建；仅当需要重新生成时按上述顺序执行。
