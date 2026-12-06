#!/usr/bin/env python3
"""运行时数据整合脚本：把 dataset/ 中全部训练数据合并为统一格式。

SFT（dataset/train/sft/，分片 15K 行）：
  - dataset/sft/code_sft_2k.parquet      （code_interpreter 轨迹）
  - dataset/sft/agentrl_sft_3k.parquet   （code_interpreter 轨迹，官方）
  - dataset/sft/swe_zero/*.parquet       （OpenHands 轨迹 → execute_bash +
                                          str_replace_editor，全量转换）

RL（dataset/train/rl/，分片 15K 行）：
  - dataset/rl/apps_rl_all.parquet       （code，test_cases stdio 判分）
  - dataset/rl/agentrl_rl_30k.parquet    （math 22.8K + science 3K + code 4.3K）
  - dataset/rl/swe_gym_verified/ + dataset/rl/swe_gym_train.parquet
                                         （SWE-Gym 重建 + sha256 校验，Docker 判分）

统一输出格式（Qwen3.5 模型输入）：
  SFT 列：messages（结构化 tool_calls，arguments 为 dict/标量）、tools（每行自己的工具集）
  RL  列：prompt、data_source、ability、reward_model.ground_truth、agent_name、
          extra_info（含 tool_selection 按行限工具）、index

幂等：输出已存在且比所有输入新时跳过；--force 强制重建。
训练脚本（recipe/qwen3.5_9b_sft.sh / grpo_tcr_qwen3.5_9b.sh）会先调用本脚本。

用法：
    python data/build_train_data.py --stage all
    python data/build_train_data.py --stage sft --force
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.tool_schemas import EXECUTE_BASH_SCHEMA, STR_REPLACE_EDITOR_SCHEMA  # noqa: E402

SHARD_SIZE = 15000  # 实测 pyarrow 26 读 >27.8K 行深层嵌套 parquet 会抛 NotImplementedError

SWE_SYSTEM_PROMPT = (
    "You are an autonomous software engineer working on a Python repository checked out at /testbed. "
    "You have access to two tools: execute_bash (run shell commands in /testbed) and "
    "str_replace_editor (view and edit files). Fix the issue described by the user by making "
    "minimal changes to non-test files, verify your fix by running tests, and finally call the "
    "submit tool with the complete git diff of your changes."
)

SWE_USER_TEMPLATE = """<uploaded_files>
/testbed
</uploaded_files>
I've uploaded a python code repository in the directory /testbed. Consider the following issue description:

<issue_description>
{problem_statement}
</issue_description>

Can you help me implement the necessary changes to the repository so that the requirements specified in the <issue_description> are met?
I've already taken care of all changes to any of the test files described in the <issue_description>. This means you DON'T have to modify the testing logic or any of the tests in any way! Your task is to make the minimal changes to non-tests files in the /testbed directory to ensure the <issue_description> is satisfied.
Follow these steps to resolve the issue:
1. As a first step, it might be a good idea to explore the repo to familiarize yourself with its structure.
2. Create a script to reproduce the error and execute it with python to confirm the error
3. Edit the source code of the repo to resolve the issue
4. Rerun your reproduce script and confirm that the error is fixed!
5. Think about edgecases and make sure your fix handles them as well
6. When you are confident the issue is fixed, run `cd /testbed && git diff` and call the submit tool with your final patch.

Your thinking should be thorough and so it's fine if it's very long."""

SWE_TOOLS = [EXECUTE_BASH_SCHEMA, STR_REPLACE_EDITOR_SCHEMA]
CODE_TOOL_SELECTION = ["code_interpreter"]
SWE_TOOL_SELECTION = ["execute_bash", "str_replace_editor", "submit"]


# ===========================================================================
# 通用工具
# ===========================================================================

def _write_shards(rows: list[dict], out_dir: str, prefix: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    outputs = []
    for start in range(0, len(rows), SHARD_SIZE):
        shard_rows = rows[start:start + SHARD_SIZE]
        path = os.path.join(out_dir, f"{prefix}_{start // SHARD_SIZE:05d}.parquet")
        pq.write_table(pa.Table.from_pylist(shard_rows), path, row_group_size=len(shard_rows))
        outputs.append(path)
    return outputs


def _fresh(outputs: list[str], inputs: list[str]) -> bool:
    """输出存在且比所有输入新 → 跳过重建。"""
    if not outputs or not all(os.path.exists(p) for p in outputs):
        return False
    newest_in = max((os.path.getmtime(p) for p in inputs if os.path.exists(p)), default=0)
    oldest_out = min(os.path.getmtime(p) for p in outputs)
    return oldest_out >= newest_in


# ===========================================================================
# SFT：swe_zero 轨迹转换
# ===========================================================================

_KEPT_TOOLS = {"execute_bash", "str_replace_editor"}
_PARAM_TYPES = {
    name: schema["function"]["parameters"]["properties"]
    for name, schema in {"execute_bash": EXECUTE_BASH_SCHEMA, "str_replace_editor": STR_REPLACE_EDITOR_SCHEMA}.items()
}


def _normalize_arguments(name: str, args: dict) -> dict:
    """参数值归一化为标量（swe_zero 不同版本序列化不一致；list/dict 转 JSON 字符串，
    Qwen3.5 chat template 渲染结果与原始 list 一致，且规避 parquet 深层嵌套读取限制）。"""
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


def _convert_swe_trajectory(traj: list[dict]) -> list[dict] | None:
    """OpenHands 事件流 → chat messages（过滤 think/finish，tool 响应按调用顺序配对）。"""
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
                if fn.get("name") in _KEPT_TOOLS and isinstance(args, str):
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
            i += 1
            j = 0
            while i < n and j < len(drop_mask) and traj[i].get("role") == "tool":
                if not drop_mask[j]:
                    out.append({"role": "tool", "content": traj[i].get("content") or ""})
                j += 1
                i += 1
        else:
            i += 1
    return out or None


def _build_sft(swe_zero_dir: str) -> tuple[list[dict], list[str]]:
    inputs = [f"{swe_zero_dir}/*.parquet", "dataset/sft/code_sft_2k.parquet",
              "dataset/sft/agentrl_sft_3k.parquet"]
    rows: list[dict] = []

    # 1) 官方/自建 code SFT 数据（已是统一格式，直接并入）
    for path in ["dataset/sft/code_sft_2k.parquet", "dataset/sft/agentrl_sft_3k.parquet"]:
        t = pq.read_table(path)
        for r in t.to_pylist():
            rows.append({"messages": r["messages"], "tools": r["tools"]})
        print(f"  {path}: {t.num_rows} rows")

    # 2) swe_zero 全量转换
    converted = 0
    for shard in sorted(glob.glob(f"{swe_zero_dir}/*.parquet")):
        table = pq.read_table(shard)
        for idx in range(table.num_rows):
            traj = table.column("trajectory")[idx].as_py()
            if not isinstance(traj, list) or not (2 <= len(traj) <= 400):
                continue
            messages = _convert_swe_trajectory(traj)
            if messages:
                rows.append({"messages": messages, "tools": SWE_TOOLS})
                converted += 1
    print(f"  swe_zero: {converted} trajectories converted")

    random.Random(42).shuffle(rows)
    return rows, inputs


# ===========================================================================
# RL：swe_gym 重建
# ===========================================================================

def _sha(v) -> str:
    if not isinstance(v, str):
        v = json.dumps(v, ensure_ascii=False)
    return hashlib.sha256(v.encode()).hexdigest()


def _as_list(v):
    return json.loads(v) if isinstance(v, str) else list(v)


def _rebuild_swe_task(row: dict, up: dict) -> tuple[dict, list[str]]:
    """忠实移植 Arist12/SWE-Gym-Verified reconstruct.py 的 rebuild()。"""
    withheld = set(row.get("withheld_fields") or [])
    needed = {"statement_appendix", "p2p_dropped", "test_patch_override", "fp_test_patch_added", "fp_added_tests"}
    if sorted(withheld & needed):
        return {}, ["withheld_input"]
    po = up["problem_statement"]
    ps = po + (row.get("statement_appendix") or "")
    tp = row.get("test_patch_override") or up["test_patch"]
    if row.get("fp_test_patch_added"):
        tp += row["fp_test_patch_added"]
    dropped = row.get("p2p_dropped") or []
    graded = [t for t in _as_list(up["PASS_TO_PASS"]) if t not in dropped] + list(row.get("fp_added_tests") or [])
    f2p = _as_list(up["FAIL_TO_PASS"])
    got = {
        "problem_statement_original": _sha(po), "problem_statement": _sha(ps), "patch": _sha(up["patch"]),
        "hints_text": _sha(up["hints_text"]), "test_patch_upstream": _sha(up["test_patch"]),
        "test_patch": _sha(tp), "FAIL_TO_PASS": _sha(f2p), "PASS_TO_PASS": _sha(graded),
    }
    bad = sorted(k for k, v in (row.get("sha256") or {}).items() if got.get(k) != v)
    full = {k: v for k, v in row.items() if k not in ("sha256", "withheld_fields", "fp_test_patch_added_sha256_as_frozen")}
    full.update({"problem_statement": ps, "test_patch": tp, "FAIL_TO_PASS": f2p, "PASS_TO_PASS": graded})
    return full, bad


def _build_rl(swe_verified_dir: str, swe_gym_parquet: str) -> tuple[list[dict], list[str]]:
    inputs = ["dataset/rl/apps_rl_all.parquet", "dataset/rl/agentrl_rl_30k.parquet",
              f"{swe_verified_dir}/tasks.jsonl", swe_gym_parquet]
    rows: list[dict] = []

    # 1) code RL（apps，test_cases stdio 判分）
    for r in pq.read_table("dataset/rl/apps_rl_all.parquet").to_pylist():
        extra = dict(r.get("extra_info") or {})
        extra["tool_selection"] = CODE_TOOL_SELECTION
        rows.append({
            "prompt": r["prompt"], "data_source": r["data_source"], "ability": r["ability"],
            "reward_model": r["reward_model"], "agent_name": "tool_agent", "extra_info": extra,
        })
    print(f"  apps_rl_all: 5000 rows")

    # 2) Open-AgentRL-30K（math 22.8K + science 3K + code 4.3K）
    n30 = 0
    for r in pq.read_table("dataset/rl/agentrl_rl_30k.parquet").to_pylist():
        extra = dict(r.get("extra_info") or {})
        extra["tool_selection"] = CODE_TOOL_SELECTION
        rows.append({
            "prompt": r["prompt"], "data_source": r["data_source"], "ability": r["ability"],
            "reward_model": r["reward_model"], "agent_name": "tool_agent", "extra_info": extra,
        })
        n30 += 1
    print(f"  agentrl_rl_30k: {n30} rows")

    # 3) SWE-Gym-Verified 重建（Docker 判分）
    upstream = {r["instance_id"]: dict(r) for r in pq.read_table(swe_gym_parquet).to_pylist()}
    n_swe = n_skip = 0
    with open(f"{swe_verified_dir}/tasks.jsonl") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    for row in tasks:
        inst = row["instance_id"]
        if inst not in upstream:
            continue
        full, bad = _rebuild_swe_task(row, upstream[inst])
        if bad or row.get("test_data_mounts"):
            n_skip += 1
            if "withheld_input" not in bad:
                print(f"  SKIP {inst}: {bad or 'external test data'}")
            continue
        gt = {
            "instance_id": inst, "repo": row["repo"], "base_commit": row["base_commit"],
            "image": row["image"], "image_digest": row.get("image_digest"),
            "test_patch": full["test_patch"], "FAIL_TO_PASS": full["FAIL_TO_PASS"],
            "PASS_TO_PASS": full["PASS_TO_PASS"],
        }
        extra = {
            "instance_id": inst, "repo": row["repo"], "image": row["image"],
            "base_commit": row["base_commit"], "tool_selection": SWE_TOOL_SELECTION,
        }
        rows.append({
            "prompt": [
                {"role": "system", "content": SWE_SYSTEM_PROMPT},
                {"role": "user", "content": SWE_USER_TEMPLATE.format(problem_statement=full["problem_statement"])},
            ],
            "data_source": "swe_gym", "ability": "code",
            "reward_model": {"ground_truth": json.dumps(gt, ensure_ascii=False)},
            "agent_name": "swe_agent", "extra_info": extra,
        })
        n_swe += 1
    print(f"  swe_gym: {n_swe} rows (skipped {n_skip})")

    random.Random(42).shuffle(rows)
    for i, r in enumerate(rows):
        r["index"] = i
    return rows, inputs


# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["sft", "rl", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage in ("sft", "all"):
        out_dir = "dataset/train/sft"
        outputs = sorted(glob.glob(f"{out_dir}/sft_*.parquet"))
        inputs = ["dataset/sft/code_sft_2k.parquet", "dataset/sft/agentrl_sft_3k.parquet"]
        inputs += sorted(glob.glob("dataset/sft/swe_zero/*.parquet"))
        print("== SFT ==")
        if args.force or not _fresh(outputs, inputs):
            for old in outputs:
                os.unlink(old)
            rows, _ = _build_sft("dataset/sft/swe_zero")
            outputs = _write_shards(rows, out_dir, "sft")
            print(f"  -> {len(rows)} rows, {len(outputs)} shards")
        else:
            print(f"  up to date: {len(outputs)} shards")

    if args.stage in ("rl", "all"):
        out_dir = "dataset/train/rl"
        outputs = sorted(glob.glob(f"{out_dir}/rl_*.parquet"))
        inputs = ["dataset/rl/apps_rl_all.parquet", "dataset/rl/agentrl_rl_30k.parquet",
                  "dataset/rl/swe_gym_verified/tasks.jsonl", "dataset/rl/swe_gym_train.parquet"]
        print("== RL ==")
        if args.force or not _fresh(outputs, inputs):
            for old in outputs:
                os.unlink(old)
            rows, _ = _build_rl("dataset/rl/swe_gym_verified", "dataset/rl/swe_gym_train.parquet")
            outputs = _write_shards(rows, out_dir, "rl")
            print(f"  -> {len(rows)} rows, {len(outputs)} shards")
        else:
            print(f"  up to date: {len(outputs)} shards")


if __name__ == "__main__":
    main()
