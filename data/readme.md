# data/ — 数据整合脚本

**一个脚本**完成全部训练数据整合（原始数据 → 统一模型输入格式）：

```bash
python3 data/build_train_data.py            # 默认 --stage all（SFT + RL）
python3 data/build_train_data.py --stage sft --force   # 只重建 SFT
```

| 阶段 | 输入（dataset/ 原始数据） | 输出（统一格式，分片 15K 行） |
|------|--------------------------|------------------------------|
| SFT | `sft/code_sft_2k.parquet` + `sft/agentrl_sft_3k.parquet` + `sft/swe_zero/*.parquet`（全量转换 OpenHands 轨迹） | `train/sft/sft_*.parquet`（~323K 条） |
| RL | `rl/apps_rl_all.parquet` + `rl/agentrl_rl_30k.parquet` + `rl/swe_gym_verified/` + `rl/swe_gym_train.parquet`（SWE-Gym 重建 + sha256 校验） | `train/rl/rl_*.parquet`（~36K 条） |

要点：

- **幂等**：输出比全部输入新时跳过，训练脚本每次启动都会调用（首次构建 SFT 约需十几分钟，之后秒过）
- **swe_zero 转换**：过滤 OpenHands 内部工具（think/finish），arguments 按工具 schema 归一化为标量（规避 pyarrow 嵌套读限制）
- **SWE-Gym 重建**：按官方 reconstruct.py 语义从上游 SWE-Gym 恢复被 sha256 withheld 的字段，逐字段校验，不一致的跳过
- **工具隔离**：每行 `extra_info.tool_selection` 限定该行可见工具（code/math → code_interpreter；swe → execute_bash + str_replace_editor + submit）
- 原始数据下载命令见 `dataset/README.md`
