#!/usr/bin/env python3
"""
Build SFT cold-start data for code agent training.

Generates ~2K multi-turn tool-use conversation examples in the parquet format
expected by MultiTurnSFTDataset (messages + tools columns).

Data sources:
  - HumanEval (164 problems)  x 3 trajectories each  =  492
  - MBPP (374 problems)       x 2 trajectories each  =  748
  - CodeContests (239 problems) x 3 trajectories each =  717
                                                    ≈ 1,957 (target: ~2K)

Each example follows the pipeline:
  system → user(problem) → assistant(analysis + tool_call) →
  tool(execution result) → assistant(diagnosis + tool_call) →
  tool(correct output) → assistant(final submission)

Assistant tool calls use the OpenAI-style structured ``tool_calls`` field, which
verl 0.10.0's ``MultiTurnSFTDataset`` feeds to ``apply_chat_template(tools=...)``;
the Qwen3.5 chat template renders them as XML <tool_call> blocks. Tool responses
use the ``tool`` role and are masked from the loss.

Only assistant-role tokens receive loss_mask=1 (handled automatically by
MultiTurnSFTDataset). Tool responses are masked out.

Usage:
    python data/build_code_sft_data.py --output data/code_sft_2k.parquet
"""

import argparse
import json
import os
import re
import sys
from typing import Any, Optional

import pandas as pd

# json-repair handles common LLM JSON output issues (unescaped quotes, control chars)
try:
    from json_repair import repair_json as _repair_json
    HAS_JSON_REPAIR = True
except ImportError:
    HAS_JSON_REPAIR = False

# APPS test cases may contain very large integers. Raise the limit.
sys.set_int_max_str_digits(0)  # 0 = unlimited

# Force unbuffered output so progress is visible in background tasks
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# ── Tool definition (shared across all examples) ─────────────────
TOOL_DEFINITION = [
    {
        "type": "function",
        "function": {
            "name": "code_interpreter",
            "description": (
                "Execute Python code and return stdout/stderr. "
                "Use this to test your code, verify correctness, "
                "and debug errors before submitting your final answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]

SYSTEM_PROMPT = (
    "You are an expert Python programmer. You have access to a code_interpreter "
    "tool that can execute Python code and return stdout/stderr. "
    "Analyze problems carefully, write code, test it using the interpreter, "
    "fix errors based on the output, and submit your final solution."
)


def build_example(
    problem: str,
    analysis: str,
    initial_code: str,
    tool_output_1: str,
    diagnosis: str,
    fixed_code: str,
    tool_output_2: str,
    final_submission: str,
) -> dict[str, Any]:
    """Build a single multi-turn SFT example (structured tool-call format).

    Assistant tool calls use the ``tool_calls`` field; ``apply_chat_template``
    renders them into the model's native format (XML for Qwen3.5). Tool replies
    use the ``tool`` role.
    """

    def _tool_call(code: str) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "code_interpreter",
                "arguments": json.dumps({"code": code}),
            },
        }

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
            {
                "role": "assistant",
                "content": f"{analysis}\n\nLet me test this with the interpreter.",
                "tool_calls": [_tool_call(initial_code)],
            },
            {"role": "tool", "content": tool_output_1},
            {
                "role": "assistant",
                "content": f"{diagnosis}\n\nLet me verify the fix.",
                "tool_calls": [_tool_call(fixed_code)],
            },
            {"role": "tool", "content": tool_output_2},
            {
                "role": "assistant",
                "content": (
                    "The code is now correct. Here is my final solution:\n\n"
                    f"```python\n{final_submission}\n```"
                ),
            },
        ],
        "tools": TOOL_DEFINITION,
    }


def load_humaneval(data_dir: str) -> list[dict]:
    """Load HumanEval problems from the canonical JSONL format."""
    path = os.path.join(data_dir, "HumanEval.jsonl")
    if not os.path.exists(path):
        print(f"[WARN] HumanEval data not found at {path}, skipping")
        return []

    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            problems.append(
                {
                    "task_id": obj.get("task_id", ""),
                    "prompt": obj.get("prompt", ""),
                    "canonical_solution": obj.get("canonical_solution", ""),
                    "test": obj.get("test", ""),
                    "entry_point": obj.get("entry_point", ""),
                    "source": "humaneval",
                }
            )
    return problems


def load_mbpp(data_dir: str) -> list[dict]:
    """Load MBPP (sanitized) problems."""
    path = os.path.join(data_dir, "mbpp.jsonl")
    if not os.path.exists(path):
        print(f"[WARN] MBPP data not found at {path}, skipping")
        return []

    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            problems.append(
                {
                    "task_id": str(obj.get("task_id", "")),
                    "prompt": obj.get("prompt", ""),
                    "code": obj.get("code", ""),
                    "test_list": obj.get("test_list", []),
                    "source": "mbpp",
                }
            )
    return problems


def load_apps(apps_dir: str, difficulty_filter: list[str] | None = None) -> list[dict]:
    """Load APPS problems from the raw directory structure.

    Each problem is in a subdirectory with:
        question.txt, input_output.json, solutions.json, metadata.json

    Args:
        apps_dir: Path to the extracted APPS directory (contains train/ and test/).
        difficulty_filter: If set, only keep problems matching these difficulties.
            Options: "introductory", "interview", "competition".

    Returns:
        List of problem dicts with task_id, prompt, solutions, test_cases, difficulty, source.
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

        # Read solutions (reference solutions for SFT data construction)
        solutions = []
        solutions_path = os.path.join(prob_dir, "solutions.json")
        if os.path.exists(solutions_path):
            with open(solutions_path, encoding="utf-8") as f:
                solutions = json.load(f)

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
                "solutions": solutions,
                "test_cases": test_cases,
                "difficulty": difficulty,
                "source": "apps",
            }
        )

    return problems


def load_codecontests(data_dir: str) -> list[dict]:
    """Load CodeContests problems from existing JSON file."""
    path = os.path.join(data_dir, "CodeContests_train.json")
    if not os.path.exists(path):
        print(f"[WARN] CodeContests data not found at {path}, skipping")
        return []

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    problems = []
    for i, item in enumerate(data):
        problems.append(
            {
                "task_id": f"codecontests_{i}",
                "prompt": item.get("question", ""),
                "test_input": item.get("test_input", []),
                "test_output": item.get("test_output", []),
                "test_method": item.get("test_method", "stdio"),
                "source": "codecontests",
            }
        )
    return problems


def generate_trajectories_with_llm(
    problems: list[dict],
    num_per_problem: int,
    output_path: str,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
):
    """
    Use an LLM to generate debug trajectories for each problem.

    The LLM is prompted to:
    1. Write an initial (intentionally buggy) solution
    2. Simulate the tool output showing the error
    3. Diagnose and fix the bug
    4. Simulate the correct tool output
    5. Provide the final correct solution

    This function is a TEMPLATE — replace with actual API calls.
    """
    import time

    try:
        from openai import OpenAI
    except ImportError:
        print("[WARN] openai package not installed. Generating skeletal data only.")
        print("       Install with: pip install openai")
        df = pd.DataFrame({"messages": [], "tools": []})
        df.to_parquet(output_path, index=False)
        return

    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] No API key found. Set DEEPSEEK_API_KEY or OPENAI_API_KEY, or pass --api-key.")
        return

    is_deepseek = "deepseek" in model.lower()
    base_url = "https://api.deepseek.com" if is_deepseek else None
    client = OpenAI(api_key=api_key, base_url=base_url)

    SYSTEM = """You are generating synthetic training data for a code agent. For each problem, create a realistic debugging trajectory.

The trajectory follows this format (MUST use these exact markers):

[ANALYSIS]
<reasoning before writing initial code>

[INITIAL_CODE]
<the buggy Python code with a common mistake>

[TOOL_OUTPUT_1]
<simulated error message or incorrect output from running initial_code>

[DIAGNOSIS]
<explanation of what went wrong>

[FIXED_CODE]
<the corrected Python code>

[TOOL_OUTPUT_2]
<simulated correct output after running the fixed code>

[FINAL_SUBMISSION]
<the final correct Python code>

RULES:
- Each section MUST start with its marker on its own line.
- Marker names are case-sensitive: [ANALYSIS], [INITIAL_CODE], [TOOL_OUTPUT_1], [DIAGNOSIS], [FIXED_CODE], [TOOL_OUTPUT_2], [FINAL_SUBMISSION]
- Put the content for each section after its marker.
- Code should be raw Python (no markdown wrapping).
- Make bugs realistic: off-by-one, missing edge case, wrong variable, logic error, etc.
- Do NOT add any extra text before the first marker or after the last section."""

    examples = []
    total = len(problems) * num_per_problem

    MARKERS = ["[ANALYSIS]", "[INITIAL_CODE]", "[TOOL_OUTPUT_1]", "[DIAGNOSIS]",
               "[FIXED_CODE]", "[TOOL_OUTPUT_2]", "[FINAL_SUBMISSION]"]
    KEY_MAP = {
        "[ANALYSIS]": "analysis", "[INITIAL_CODE]": "initial_code",
        "[TOOL_OUTPUT_1]": "tool_output_1", "[DIAGNOSIS]": "diagnosis",
        "[FIXED_CODE]": "fixed_code", "[TOOL_OUTPUT_2]": "tool_output_2",
        "[FINAL_SUBMISSION]": "final_submission",
    }

    def _parse_markers(text):
        """Parse marker-based format: [KEY]\\n content ..."""
        result = {}
        positions = []
        for marker in MARKERS:
            for m in re.finditer(rf"^{re.escape(marker)}\s*\n", text, re.MULTILINE):
                positions.append((m.start(), marker))
        positions.sort()

        if len(positions) < 3:  # lowered from 5 to accept partial outputs
            return None

        for i, (pos, marker) in enumerate(positions):
            nl = text.index('\n', pos)
            content_start = nl + 1
            content_end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
            content = text[content_start:content_end].strip()
            result[KEY_MAP[marker]] = content

        return result if len(result) >= 5 else None

    for prob in problems[:]:
        # Skip very long problems (slow API, prone to truncated output)
        if len(prob['prompt']) > 2500:
            continue

        for variant in range(num_per_problem):
            bug_types = [
                "off-by-one error",
                "missing edge case handling",
                "wrong variable reference",
                "incorrect return type",
                "logic error in condition",
            ]
            bug_type = bug_types[variant % len(bug_types)]

            # Truncate prompt to 1500 chars to speed up API calls
            short_prompt = prob['prompt'][:1500]

            user_prompt = f"""Problem ({prob['source']} / {prob['task_id']}):

{short_prompt}

---
Create a debugging trajectory where the initial code has a {bug_type}.
Use the exact marker format described in the system prompt."""

            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.8,
                )
                raw = response.choices[0].message.content

                # Parse marker-based format (primary method)
                traj = _parse_markers(raw)

                # Fallback: try JSON repair
                if traj is None and HAS_JSON_REPAIR:
                    try:
                        fixed = _repair_json(raw)
                        traj = json.loads(fixed)
                    except Exception:
                        pass

                # Second fallback: standard JSON with strict=False
                if traj is None:
                    for attempt in range(2):
                        try:
                            if attempt == 0:
                                traj = json.loads(raw, strict=False)
                            else:
                                match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
                                if match:
                                    traj = json.loads(match.group(1), strict=False)
                            if traj is not None:
                                break
                        except (json.JSONDecodeError, TypeError):
                            continue

                if traj is None:
                    print(f"[WARN] Failed to parse for {prob['task_id']} variant {variant}, raw[:200]={raw[:200]}")
                    continue

                # Use .get() with fallbacks for robustness against partial outputs
                example = build_example(
                    problem=prob["prompt"],
                    analysis=traj.get("analysis", "Let me analyze this problem step by step."),
                    initial_code=traj.get("initial_code", "# code placeholder\npass"),
                    tool_output_1=traj.get("tool_output_1", "[ERROR] Code execution failed."),
                    diagnosis=traj.get("diagnosis", "The code has a bug that needs fixing."),
                    fixed_code=traj.get("fixed_code", traj.get("initial_code", "# fixed code\npass")),
                    tool_output_2=traj.get("tool_output_2", "[stdout]\nCorrect output."),
                    final_submission=traj.get("final_submission", traj.get("fixed_code", "# final code\npass")),
                )
                examples.append(example)

                if len(examples) % 50 == 0:
                    print(f"  ... generated {len(examples)}/{total} examples")
                    # Intermediate save
                    pd.DataFrame(examples).to_parquet(output_path, index=False)

            except Exception as e:
                print(f"[ERROR] Failed on {prob['task_id']} variant {variant}: {e}")
                continue

            time.sleep(0.5)  # rate limit

    df = pd.DataFrame(examples)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} examples to {output_path}")


def generate_skeletal_data(problems: list[dict], num_per_problem: int, output_path: str):
    """Generate placeholder trajectories without an LLM (for testing the pipeline).

    Each trajectory has a simple "add two numbers" pattern that demonstrates
    the format but is not real training data.
    """
    examples = []
    for prob in problems:
        for v in range(num_per_problem):
            example = build_example(
                problem=prob["prompt"],
                analysis="Let me analyze this problem step by step...",
                initial_code="# Initial buggy version\ndef solve():\n    pass\n",
                tool_output_1="[ERROR] TypeError: ...",
                diagnosis="The error is caused by...",
                fixed_code="# Fixed version\ndef solve():\n    return 0\n",
                tool_output_2="[stdout]\n0",
                final_submission="# Final correct solution\ndef solve():\n    return 0\n",
            )
            examples.append(example)

    df = pd.DataFrame(examples)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} skeletal examples to {output_path}")
    print("[WARN] These are placeholder trajectories. Use generate_trajectories_with_llm for real data.")


def main():
    parser = argparse.ArgumentParser(description="Build SFT data for code agent training")
    parser.add_argument("--output", default="dataset/sft/code_sft_2k.parquet", help="Output parquet path")
    parser.add_argument("--data-dir", default="data", help="Directory with source problem files")
    parser.add_argument("--apps-dir", default="dataset/APPS/APPS/APPS",
                        help="Path to extracted APPS directory (contains train/ and test/)")
    parser.add_argument("--apps-difficulty", nargs="*", default=["introductory"],
                        choices=["introductory", "interview", "competition"],
                        help="APPS difficulty levels to include (default: introductory only)")
    parser.add_argument("--mode", choices=["skeletal", "llm"], default="skeletal",
                        help="'skeletal' for pipeline testing, 'llm' for real data generation")
    parser.add_argument("--api-key", default=None, help="API key (defaults to $DEEPSEEK_API_KEY)")
    parser.add_argument("--model", default="deepseek-chat", help="LLM model name (deepseek-chat, gpt-4o, etc.)")
    parser.add_argument("--trajectories-per-problem", type=int, default=2,
                        help="Number of debug trajectories per problem")
    args = parser.parse_args()

    # Load source problems
    humaneval = load_humaneval(args.data_dir)
    mbpp = load_mbpp(args.data_dir)
    codecontests = load_codecontests(args.data_dir)
    apps = load_apps(args.apps_dir, difficulty_filter=set(args.apps_difficulty))

    print(f"Loaded: HumanEval={len(humaneval)}, MBPP={len(mbpp)}, "
          f"CodeContests={len(codecontests)}, APPS={len(apps)}")

    # NOTE: HumanEval and MBPP are EVAL-ONLY. They should NOT be used for SFT training.
    # Use APPS + CodeContests for training data construction.
    # Uncomment the line below to include eval datasets (not recommended):
    # all_problems = humaneval + mbpp + codecontests + apps

    # Training data sources only (APPS + CodeContests)
    all_problems = []
    for p in codecontests:
        p.setdefault("source", "codecontests")
        all_problems.append(p)
    for p in apps:
        p.setdefault("source", "apps")
        all_problems.append(p)

    print(f"Total training problems: {len(all_problems)}")
    print(f"  APPS: {len(apps)}, CodeContests: {len(codecontests)}")
    print(f"Target: ~{len(all_problems) * args.trajectories_per_problem} SFT examples "
          f"({args.trajectories_per_problem} trajectories/problem)")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if args.mode == "llm":
        generate_trajectories_with_llm(
            problems=all_problems,
            num_per_problem=args.trajectories_per_problem,
            output_path=args.output,
            api_key=args.api_key,
            model=args.model,
        )
    else:
        generate_skeletal_data(
            problems=all_problems,
            num_per_problem=args.trajectories_per_problem,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
