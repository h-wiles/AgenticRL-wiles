# Copyright 2025 Open-AgentRL Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""
Custom reward function for code agent GRPO training.

Computes rewards by extracting the final Python code from the solution,
running it against ground-truth test cases via subprocess, and applying:
- Anti-hacking penalty: discourage tool avoidance (<=1 turn, not passing)
- Overlong trajectory penalty: progressive punishment beyond max_turns
- Efficiency bonus: reward solutions that pass within few turns

The function signature matches what NaiveRewardManager/DAPORewardManager
expect: compute_score(data_source, solution_str, ground_truth, extra_info).
"""

import json
import logging
import os
import re
import subprocess
import tempfile
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── constants ──────────────────────────────────────────────────
MAX_TURNS = 5                  # max tool-call rounds before penalty
OVERLONG_PENALTY_PER_TURN = 0.2  # penalty per extra turn beyond MAX_TURNS
ANTI_HACK_PENALTY = 0.3         # penalty when <=1 turn and not passing
EFFICIENCY_BONUS_PER_TURN = 0.1  # bonus per turn saved below 3 (when passing)
MAX_SCORE = 1.0
MIN_SCORE = -2.0

# Pattern to extract code blocks
CODE_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


# ── helpers ────────────────────────────────────────────────────

def _extract_final_code(solution_str: str) -> Optional[str]:
    """Extract the last Python code block from the solution text."""
    matches = CODE_BLOCK_RE.findall(solution_str)
    if not matches:
        return None
    return matches[-1].strip()


def _execute_code_stdio(
    code: str, input_str: str, timeout: int = 10
) -> tuple[bool, str]:
    """Execute code with stdio input. Returns (success, stripped_output)."""
    fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="rl_eval_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)
        result = subprocess.run(
            ["python3", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input_str,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        return result.returncode == 0, result.stdout.strip()
    except subprocess.TimeoutExpired:
        return False, ""
    except Exception:
        return False, ""
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _run_test_cases(
    code: str,
    test_cases: list[dict[str, str]],
    timeout: int = 10,
) -> tuple[int, int]:
    """Run code against test cases. Returns (passed, total)."""
    if not test_cases:
        return 0, 0

    passed = 0
    for tc in test_cases:
        inp = tc.get("input", "")
        expected = tc.get("expected_output", "").strip()
        success, output = _execute_code_stdio(code, inp, timeout)
        if success and output == expected:
            passed += 1

    return passed, len(test_cases)


# ── main entry point ───────────────────────────────────────────

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict[str, Any]] = None,
) -> dict:
    """Compute reward score for a code-generation trajectory.

    Args:
        data_source: Dataset identifier (e.g. "humaneval", "mbpp").
        solution_str: The full multi-turn conversation text.
        ground_truth: JSON string or dict with:
            - "test_cases": list of {"input": str, "expected_output": str}
            - "test_method": "stdio" (currently only stdio supported)
        extra_info: May contain "num_turns" (int, injected by ToolAgentLoop),
            "rollout_reward_scores", etc.

    Returns:
        dict with keys: "score" (float), "acc" (bool), "pred" (str|None),
            "num_turns" (int), "pass_rate" (float).
    """
    extra_info = extra_info or {}
    num_turns = int(extra_info.get("num_turns", 0))

    # ── 1. Parse ground truth ────────────────────────────────
    if isinstance(ground_truth, str):
        try:
            ground_truth = json.loads(ground_truth)
        except (json.JSONDecodeError, TypeError):
            logger.warning(f"Failed to parse ground_truth JSON for {data_source}")
            return {
                "score": -1.5,
                "acc": False,
                "pred": None,
                "num_turns": num_turns,
                "pass_rate": 0.0,
            }

    test_cases = ground_truth.get("test_cases", []) if isinstance(ground_truth, dict) else []

    # ── 2. Extract final code ────────────────────────────────
    final_code = _extract_final_code(solution_str)
    if final_code is None:
        return {
            "score": float(MIN_SCORE),
            "acc": False,
            "pred": None,
            "num_turns": num_turns,
            "pass_rate": 0.0,
        }

    # ── 3. Execute against test cases ────────────────────────
    passed, total = _run_test_cases(final_code, test_cases)
    pass_rate = passed / total if total > 0 else 0.0
    acc = (passed == total and total > 0)

    # ── 4. Base score ────────────────────────────────────────
    if total == 0:
        base_score = -1.0  # no way to verify
    else:
        base_score = pass_rate

    # ── 5. Anti-hacking penalty (discourage tool avoidance) ──
    if num_turns <= 1 and not acc:
        base_score -= ANTI_HACK_PENALTY

    # ── 6. Overlong trajectory penalty (progressive) ──────────
    if num_turns > MAX_TURNS and not acc:
        overlong_penalty = (num_turns - MAX_TURNS) * OVERLONG_PENALTY_PER_TURN
        base_score = max(MIN_SCORE, base_score - overlong_penalty)

    # ── 7. Efficiency bonus (reward quick correct solutions) ──
    if acc and num_turns <= 3:
        bonus = EFFICIENCY_BONUS_PER_TURN * (3 - num_turns)
        base_score = min(MAX_SCORE, base_score + bonus)

    return {
        "score": float(base_score),
        "acc": acc,
        "pred": final_code,
        "num_turns": num_turns,
        "pass_rate": pass_rate,
    }
