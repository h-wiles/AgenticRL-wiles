#!/usr/bin/env python3
"""SWE-Gym-Verified → verl RL 训练数据（dataset/rl/swe_gym_rl.parquet）。

SWE-Gym-Verified 的 tasks.jsonl 把 problem_statement/patch/test_patch/FAIL_TO_PASS/
PASS_TO_PASS 内容 withheld 掉了（只留 sha256）。本脚本按官方 reconstruct.py 的
语义用公开 SWE-Gym 数据（revision bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb）
逐字段重建并校验 sha256：

- statement_appendix 追加到 problem_statement；test_patch_override 覆盖 test_patch
- p2p_dropped 从 PASS_TO_PASS 中剔除；fp_test_patch_added/fp_added_tests 追加（如有）
- 8 个字段逐一比对 sha256，不一致的行跳过并报告
- test_data_mounts 非空的任务依赖外部测试数据文件（未随数据集分发），跳过

输出列（verl 0.10.0 约定）：
    prompt（system+user）、data_source、ability、reward_model.ground_truth、
    agent_name="swe_agent"（路由到 SweAgentLoop）、extra_info（任务元信息）、index

用法：
    python data/build_swe_rl_data.py \
        --tasks dataset/rl/swe_gym_verified/tasks.jsonl \
        --swe-gym dataset/rl/swe_gym_train.parquet \
        --output dataset/rl/swe_gym_rl.parquet
"""
import argparse
import hashlib
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

SWE_SYSTEM_PROMPT = (
    "You are an autonomous software engineer working on a Python repository checked out at /testbed. "
    "You have access to two tools: execute_bash (run shell commands in /testbed) and "
    "str_replace_editor (view and edit files). Fix the issue described by the user by making "
    "minimal changes to non-test files, verify your fix by running tests, and finally call the "
    "submit tool with the complete git diff of your changes."
)

USER_TEMPLATE = """<uploaded_files>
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

# reconstruct.py 的 NEEDED 字段（withheld 时无法重建）
_NEEDED = {"statement_appendix", "p2p_dropped", "test_patch_override", "fp_test_patch_added", "fp_added_tests"}


def sha(v) -> str:
    if not isinstance(v, str):
        v = json.dumps(v, ensure_ascii=False)
    return hashlib.sha256(v.encode()).hexdigest()


def as_list(v):
    return json.loads(v) if isinstance(v, str) else list(v)


def rebuild(row: dict, up: dict) -> tuple[dict, list[str]]:
    """忠实移植 Arist12/SWE-Gym-Verified reconstruct.py 的 rebuild()。

    返回 (完整任务行, sha256 不一致的字段列表)。"""
    withheld = set(row.get("withheld_fields") or [])
    if sorted(withheld & _NEEDED):
        return {}, ["withheld_input"]  # 无法重建的行

    po = up["problem_statement"]
    ps = po + (row.get("statement_appendix") or "")
    tp = row.get("test_patch_override") or up["test_patch"]
    if row.get("fp_test_patch_added"):
        tp += row["fp_test_patch_added"]
    dropped = row.get("p2p_dropped") or []
    graded = [t for t in as_list(up["PASS_TO_PASS"]) if t not in dropped] + list(row.get("fp_added_tests") or [])
    f2p = as_list(up["FAIL_TO_PASS"])

    got = {
        "problem_statement_original": sha(po),
        "problem_statement": sha(ps),
        "patch": sha(up["patch"]),
        "hints_text": sha(up["hints_text"]),
        "test_patch_upstream": sha(up["test_patch"]),
        "test_patch": sha(tp),
        "FAIL_TO_PASS": sha(f2p),
        "PASS_TO_PASS": sha(graded),
    }
    bad = sorted(k for k, v in (row.get("sha256") or {}).items() if got.get(k) != v)
    full = {k: v for k, v in row.items() if k not in ("sha256", "withheld_fields", "fp_test_patch_added_sha256_as_frozen")}
    full.update({
        "problem_statement": ps,
        "test_patch": tp,
        "FAIL_TO_PASS": f2p,
        "PASS_TO_PASS": graded,
    })
    return full, bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="dataset/rl/swe_gym_verified/tasks.jsonl")
    parser.add_argument("--swe-gym", default="dataset/rl/swe_gym_train.parquet",
                        help="SWE-Gym/SWE-Gym train parquet（revision bb94ed9e）")
    parser.add_argument("--output", default="dataset/rl/swe_gym_rl.parquet")
    parser.add_argument("--max-tasks", type=int, default=0, help="0 = 全部")
    args = parser.parse_args()

    upstream = {r["instance_id"]: dict(r) for r in pq.read_table(args.swe_gym).to_pylist()}
    print(f"upstream SWE-Gym rows: {len(upstream)}")

    rows, n_mismatch, n_mounts, n_withheld, n_missing = [], 0, 0, 0, 0
    with open(args.tasks) as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    for row in tasks:
        if args.max_tasks and len(rows) >= args.max_tasks:
            break
        inst = row["instance_id"]
        if inst not in upstream:
            n_missing += 1
            continue
        full, bad = rebuild(row, upstream[inst])
        if "withheld_input" in bad:
            n_withheld += 1
            continue
        if bad:
            n_mismatch += 1
            print(f"  SKIP {inst}: sha256 mismatch on {bad}")
            continue
        if row.get("test_data_mounts"):
            n_mounts += 1
            print(f"  SKIP {inst}: needs external test data files (test_data_mounts)")
            continue

        gt = {
            "instance_id": inst,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "image": row["image"],
            "image_digest": row.get("image_digest"),
            "test_patch": full["test_patch"],
            "FAIL_TO_PASS": full["FAIL_TO_PASS"],
            "PASS_TO_PASS": full["PASS_TO_PASS"],
        }
        rows.append({
            "prompt": [
                {"role": "system", "content": SWE_SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(problem_statement=full["problem_statement"])},
            ],
            "data_source": "swe_gym",
            "ability": "code",
            "reward_model": {"ground_truth": json.dumps(gt, ensure_ascii=False)},
            "agent_name": "swe_agent",
            "extra_info": {
                "instance_id": inst,
                "repo": row["repo"],
                "image": row["image"],
                "base_commit": row["base_commit"],
            },
            "index": len(rows),
        })

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.output)
    print(f"built {len(rows)} RL rows -> {args.output}")
    print(f"skipped: sha256-mismatch={n_mismatch}, external-test-data={n_mounts}, "
          f"withheld={n_withheld}, not-in-upstream={n_missing}")


if __name__ == "__main__":
    main()
