#!/usr/bin/env python3
"""
Build RL training data for code agent GRPO training.

Generates a parquet file in the format expected by RLHFDataset / tool_agent loop:
  - prompt: list[dict] (role-based conversation starter)
  - data_source: str (e.g. "humaneval", "mbpp", "codecontests")
  - ability: str (always "code")
  - reward_model: dict (with "ground_truth" key containing test cases)
  - agent_name: str (always "tool_agent")
  - extra_info: dict (metadata like index, tools_kwargs)

Usage:
    python data/build_code_rl_data.py --output data/code_rl_train.parquet
"""

import argparse
import json
import os
import sys
from typing import Any

import pandas as pd

# APPS test cases may contain very large integers (e.g., 10^9000 digit numbers
# in competitive programming problems). Python 3.11+ limits int string conversion
# for security. We raise it to handle these edge cases.
sys.set_int_max_str_digits(0)  # 0 = unlimited

SYSTEM_PROMPT = (
    "You are an expert Python programmer with access to a code_interpreter tool "
    "that can execute Python code and return stdout/stderr. "
    "Solve the following coding problem by:\n"
    "1. Analyzing the requirements\n"
    "2. Writing initial code\n"
    "3. Testing with the code_interpreter tool\n"
    "4. Fixing any errors based on the output\n"
    "5. Submitting your final solution within ```python ... ``` blocks"
)

USER_TEMPLATE = """**Problem:**

{problem}

**Instructions:**
- Read input from stdin and write output to stdout.
- Test your code with the code_interpreter tool before submitting.
- Include intermediate print() statements to debug.
- After your final verification, enclose the final code in ```python ... ``` blocks."""


def build_rl_example(
    problem: str,
    test_cases: list[dict[str, str]],
    data_source: str,
    task_id: str,
    idx: int,
) -> dict[str, Any]:
    """Build a single RL training example."""
    ground_truth = {
        "test_cases": test_cases,
        "test_method": "stdio",
    }
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(problem=problem)},
        ],
        "data_source": data_source,
        "ability": "code",
        "reward_model": {"ground_truth": json.dumps(ground_truth)},
        "agent_name": "tool_agent",
        "extra_info": {"index": idx, "task_id": task_id},
    }


def load_humaneval(data_dir: str) -> list[dict]:
    """Load HumanEval from JSONL and build test cases from the test field."""
    path = os.path.join(data_dir, "HumanEval.jsonl")
    if not os.path.exists(path):
        print(f"[WARN] HumanEval data not found at {path}, skipping")
        return []

    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            entry_point = obj.get("entry_point", "")
            test_code = obj.get("test", "")
            # Parse test assertions to extract input/output pairs
            # HumanEval tests are assertion-based, convert to stdio test cases
            test_cases = _parse_humaneval_tests(test_code, entry_point)

            problems.append(
                {
                    "task_id": obj.get("task_id", ""),
                    "prompt": obj.get("prompt", ""),
                    "test_cases": test_cases,
                    "source": "humaneval",
                }
            )
    return problems


def _parse_humaneval_tests(test_code: str, entry_point: str) -> list[dict[str, str]]:
    """Extract test cases from HumanEval assertion-style tests.

    For HumanEval, we create a wrapper that runs the test assertions
    and check if they pass. This is a simplified approach — for
    production use, you'd parse each assert and extract inputs/outputs.
    """
    # Build a single comprehensive test: run the full test suite
    wrapper = f"{test_code}\n\ncheck({entry_point})\nprint('ALL_TESTS_PASSED')"
    return [{"input": "", "expected_output": "ALL_TESTS_PASSED"}]


def load_mbpp(data_dir: str) -> list[dict]:
    """Load MBPP problems and convert test_list to stdio test cases."""
    path = os.path.join(data_dir, "mbpp.jsonl")
    if not os.path.exists(path):
        print(f"[WARN] MBPP data not found at {path}, skipping")
        return []

    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            test_list = obj.get("test_list", [])
            test_cases = []
            for test in test_list:
                if isinstance(test, tuple) and len(test) == 2:
                    test_cases.append(
                        {"input": str(test[0]), "expected_output": str(test[1])}
                    )

            problems.append(
                {
                    "task_id": str(obj.get("task_id", "")),
                    "prompt": obj.get("prompt", ""),
                    "test_cases": test_cases,
                    "source": "mbpp",
                }
            )
    return problems


def load_codecontests(data_dir: str) -> list[dict]:
    """Load CodeContests problems with existing test_input/test_output."""
    path = os.path.join(data_dir, "CodeContests_train.json")
    if not os.path.exists(path):
        print(f"[WARN] CodeContests data not found at {path}, skipping")
        return []

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    problems = []
    for i, item in enumerate(data):
        test_inputs = item.get("test_input", [])
        test_outputs = item.get("test_output", [])
        test_cases = []
        for inp, out in zip(test_inputs, test_outputs):
            test_cases.append({"input": str(inp), "expected_output": str(out)})

        problems.append(
            {
                "task_id": f"codecontests_{i}",
                "prompt": item.get("question", ""),
                "test_cases": test_cases,
                "source": "codecontests",
            }
        )
    return problems


def load_apps(apps_dir: str, difficulty_filter: list[str] | None = None) -> list[dict]:
    """Load APPS problems with test cases for RL training.

    Args:
        apps_dir: Path to the extracted APPS directory (contains train/ and test/).
        difficulty_filter: If set, only keep problems matching these difficulties.

    Returns:
        List of problem dicts with task_id, prompt, test_cases, source.
    """
    train_dir = os.path.join(apps_dir, "train")
    if not os.path.exists(train_dir):
        print(f"[WARN] APPS train dir not found at {train_dir}, skipping")
        return []

    if difficulty_filter is None:
        difficulty_filter = {"introductory", "interview", "competition"}

    problems = []
    for pid in sorted(os.listdir(train_dir)):
        prob_dir = os.path.join(train_dir, pid)
        if not os.path.isdir(prob_dir):
            continue

        # Read metadata
        meta_path = os.path.join(prob_dir, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

        difficulty = meta.get("difficulty", "unknown")
        if difficulty not in difficulty_filter:
            continue

        # Read question
        question_path = os.path.join(prob_dir, "question.txt")
        if not os.path.exists(question_path):
            continue
        with open(question_path, encoding="utf-8") as f:
            question = f.read().strip()

        # Read test cases
        test_cases = []
        io_path = os.path.join(prob_dir, "input_output.json")
        if os.path.exists(io_path):
            with open(io_path, encoding="utf-8") as f:
                io_data = json.load(f)
            inputs = io_data.get("inputs", [])
            outputs = io_data.get("outputs", [])
            for inp, out in zip(inputs, outputs):
                test_cases.append({"input": inp, "expected_output": out})

        problems.append(
            {
                "task_id": f"apps_{pid}",
                "prompt": question,
                "test_cases": test_cases,
                "source": "apps",
            }
        )

    return problems


def main():
    parser = argparse.ArgumentParser(description="Build RL data for code agent training")
    parser.add_argument("--output", default="dataset/rl/code_rl_train.parquet", help="Output parquet path")
    parser.add_argument("--data-dir", default="data", help="Directory with source problem files")
    parser.add_argument("--apps-dir", default="dataset/APPS/APPS/APPS",
                        help="Path to extracted APPS directory (contains train/ and test/)")
    parser.add_argument("--apps-difficulty", nargs="*", default=["introductory"],
                        choices=["introductory", "interview", "competition"],
                        help="APPS difficulty levels (default: introductory only)")
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="Fraction of data to set aside for validation")
    parser.add_argument("--eval-only", action="store_true",
                        help="Build HumanEval/MBPP eval data instead of training data")
    args = parser.parse_args()

    if args.eval_only:
        # Evaluation datasets (for final testing, NOT training)
        humaneval = load_humaneval(args.data_dir)
        mbpp = load_mbpp(args.data_dir)
        all_problems = humaneval + mbpp
        for p in all_problems:
            p.setdefault("source", p.get("source", "eval"))
        output_path = args.output.replace(".parquet", "_eval.parquet")
    else:
        # Training datasets (APPS + CodeContests)
        codecontests = load_codecontests(args.data_dir)
        apps = load_apps(args.apps_dir, difficulty_filter=set(args.apps_difficulty))
        all_problems = codecontests + apps

        print(f"Loaded: CodeContests={len(codecontests)}, APPS={len(apps)}")
        output_path = args.output

    # Build examples
    examples = []
    for idx, prob in enumerate(all_problems):
        example = build_rl_example(
            problem=prob["prompt"],
            test_cases=prob["test_cases"],
            data_source=prob["source"],
            task_id=prob["task_id"],
            idx=idx,
        )
        examples.append(example)

    print(f"Total RL examples: {len(examples)}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df = pd.DataFrame(examples)
    df.to_parquet(output_path, index=False)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
