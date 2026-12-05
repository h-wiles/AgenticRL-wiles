#!/usr/bin/env python3
"""swe_zero（OpenHands 轨迹）→ verl SFT 格式（messages + tools 结构化 tool_calls）。

- 保留 execute_bash / str_replace_editor 调用，过滤 OpenHands 内部工具 think/finish
- assistant tool_calls 的 arguments 由 JSON 字符串解析为 dict（Qwen3.5 chat template 要求）
- system 替换为统一的 SWE agent system prompt（与 RL 阶段 prompt 一致）
- tool 响应与保留的工具调用按顺序配对

用法：
    python data/build_swe_sft_data.py \
        --swe-zero-dir dataset/sft/swe_zero \
        --output dataset/sft/swe_sft.parquet \
        --max-trajectories 30000
"""
import argparse
import glob
import json
import os
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recipe.swe_agent.tool_schemas import EXECUTE_BASH_SCHEMA, STR_REPLACE_EDITOR_SCHEMA  # noqa: E402

SWE_SYSTEM_PROMPT = (
    "You are an autonomous software engineer working on a Python repository checked out at /testbed. "
    "You have access to two tools: execute_bash (run shell commands in /testbed) and "
    "str_replace_editor (view and edit files). Fix the issue described by the user by making "
    "minimal changes to non-test files, verify your fix by running tests, and finally call the "
    "submit tool with the complete git diff of your changes."
)

KEPT_TOOLS = {"execute_bash", "str_replace_editor"}
TOOLS = [EXECUTE_BASH_SCHEMA, STR_REPLACE_EDITOR_SCHEMA]

# 各工具参数的 JSON schema 类型（与 tool_schemas.py 保持一致，用于归一化）
_PARAM_TYPES = {
    name: schema["function"]["parameters"]["properties"]
    for name, schema in {
        "execute_bash": EXECUTE_BASH_SCHEMA,
        "str_replace_editor": STR_REPLACE_EDITOR_SCHEMA,
    }.items()
}


def _normalize_arguments(name: str, args: dict) -> dict:
    """把参数值归一化为标量（swe_zero 不同版本序列化不一致）。

    list/dict 值序列化为 JSON 字符串：Qwen3.5 chat template 对
    `arguments|items` 的渲染结果与原始 list 完全一致（如 "[1, 100]"），
    且避免 parquet 深层嵌套（部分 pyarrow 版本读嵌套 list-in-struct 有限制，
    官方 SFT 数据集的 arguments 也全是标量）。
    """
    props = _PARAM_TYPES.get(name, {})
    out = {}
    for k, v in args.items():
        spec = props.get(k) or {}
        ptype = (spec.get("type") or "").lower()
        if isinstance(v, str) and ptype == "array":
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                continue
        if isinstance(v, (list, dict)):
            v = json.dumps(v, ensure_ascii=False)
        elif ptype == "integer" and isinstance(v, str):
            try:
                v = int(v)
            except ValueError:
                continue
        out[k] = v
    return out


def convert_trajectory(traj: list[dict]) -> list[dict] | None:
    """OpenHands 事件流 → chat messages。过滤 think/finish，arguments str→dict。"""
    out: list[dict] = []
    i, n = 0, len(traj)
    while i < n:
        e = traj[i]
        role = e.get("role")
        if role == "system":
            out.append({"role": "system", "content": SWE_SYSTEM_PROMPT})
            i += 1
        elif role == "user":
            out.append({"role": "user", "content": e.get("content") or ""})
            i += 1
        elif role == "assistant":
            content = e.get("content") or ""
            raw_calls = list(e.get("tool_calls") or [])
            kept, drop_mask = [], []
            for tc in raw_calls:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if fn.get("name") in KEPT_TOOLS and isinstance(args, str):
                    try:
                        parsed = _normalize_arguments(fn["name"], json.loads(args))
                    except json.JSONDecodeError:
                        drop_mask.append(True)
                        continue
                    kept.append({"type": "function", "function": {"name": fn["name"], "arguments": parsed}})
                    drop_mask.append(False)
                else:
                    drop_mask.append(True)
            if kept:
                out.append({"role": "assistant", "content": content, "tool_calls": kept})
            elif content.strip():
                out.append({"role": "assistant", "content": content})
            # 消费紧随其后的 tool 响应：按原始调用顺序，只保留 kept 调用对应的响应
            i += 1
            j = 0
            while i < n and j < len(drop_mask) and traj[i].get("role") == "tool":
                if not drop_mask[j]:
                    out.append({"role": "tool", "content": traj[i].get("content") or ""})
                j += 1
                i += 1
        else:
            # 孤立 tool 响应（无前置调用）丢弃，避免破坏交替格式
            i += 1
    return out or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swe-zero-dir", default="dataset/sft/swe_zero")
    parser.add_argument("--output-dir", default="dataset/sft/swe_sft",
                        help="分片输出目录（每片 --shard-size 行）")
    parser.add_argument("--shard-size", type=int, default=15000,
                        help="每片行数。实测 pyarrow 26 读 list<struct> 嵌套列在 ~27.8K 行处"
                             "切 chunked 输出会抛 NotImplementedError，15K 留足余量")
    parser.add_argument("--max-trajectories", type=int, default=30000,
                        help="采样轨迹总数（swe_zero 全量 318K，默认取 30K）")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    shards = sorted(glob.glob(os.path.join(args.swe_zero_dir, "*.parquet")))
    if not shards:
        raise SystemExit(f"no parquet shards under {args.swe_zero_dir}")

    random.seed(args.seed)
    per_shard = max(1, args.max_trajectories // len(shards))
    rows, converted, skipped = [], 0, 0
    for shard in shards:
        table = pq.read_table(shard)
        cols = table.column_names
        traj_col = "trajectory"
        if traj_col not in cols:
            continue
        candidates = list(range(table.num_rows))
        random.shuffle(candidates)
        for idx in candidates[:per_shard]:
            traj = table.column(traj_col)[idx].as_py()
            if not isinstance(traj, list) or not (2 <= len(traj) <= 400):
                skipped += 1
                continue
            messages = convert_trajectory(traj)
            if not messages:
                skipped += 1
                continue
            rows.append({"messages": messages, "tools": TOOLS})
            converted += 1
            if len(rows) >= args.max_trajectories:
                break
        if len(rows) >= args.max_trajectories:
            break

    os.makedirs(args.output_dir, exist_ok=True)
    outputs = []
    for start in range(0, len(rows), args.shard_size):
        shard_rows = rows[start:start + args.shard_size]
        path = os.path.join(args.output_dir, f"swe_sft_{start // args.shard_size:05d}.parquet")
        # 单 row group：多 row group 读嵌套列在部分 pyarrow 版本不支持
        pq.write_table(pa.Table.from_pylist(shard_rows), path, row_group_size=len(shard_rows))
        outputs.append(path)
    print(f"converted {converted} trajectories (skipped {skipped}) -> {len(outputs)} shards:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
