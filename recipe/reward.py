# Copyright 2025 Open-AgentRL Contributors
"""统一奖励函数：按 data_source 分派到对应判分逻辑。

- swe_gym            → Docker 容器内跑测试（swe-bench 语义，F2P/P2P 通过率）
- code（apps/codecontests，gt 含 test_cases）
                     → 本地 stdio 测试用例执行 + 反破解/超长惩罚/效率奖励
- code（taco/leetcode，gt 为 entry_point/test_code）
                     → verl 内置 code_math（LiveCodeBench 判分）
- 其余（math/science）→ verl 内置 math_dapo（\\boxed{} 严格匹配）

签名遵循 verl 0.10.0 legacy reward manager 约定：
    compute_score(data_source, solution_str, ground_truth, extra_info) -> dict
"""
import json
import logging
import os
import re
import subprocess
import tempfile
from typing import Any, Optional

from verl.utils.reward_score import math_dapo
from verl.utils.reward_score.livecodebench import code_math

logger = logging.getLogger(__name__)

# ── code（test_cases 格式）判分参数 ────────────────────────────
MAX_TURNS = 5
OVERLONG_PENALTY_PER_TURN = 0.2
ANTI_HACK_PENALTY = 0.3
EFFICIENCY_BONUS_PER_TURN = 0.1
MAX_SCORE = 1.0
MIN_SCORE = -2.0

CODE_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)

# ── swe 判分（原 recipe/swe_agent/reward.py）──────────────────
import hashlib  # noqa: E402
import shutil  # noqa: E402
import uuid  # noqa: E402

_GRADE_CACHE: dict[tuple[str, str], float] = {}


def _run(cmd: list[str], timeout: int = 600) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return -1, f"(timed out after {timeout}s)"
    except FileNotFoundError:
        return -1, "docker not found on this machine"


def _extract_patch(solution_str: str) -> Optional[str]:
    """取最后一个 submit 的 <parameter=patch>；回退 ```diff 代码块。"""
    blocks = re.findall(r"<parameter=patch>(.*?)</parameter>", solution_str, re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```(?:diff)?[ \t]*\r?\n(.*?)```", solution_str, re.DOTALL)
    if not blocks:
        return None
    patch = blocks[-1]
    patch = (
        patch.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        .replace("&quot;", '"').replace("&#39;", "'").replace("&apos;", "'")
    ).strip()
    if not patch or not any(m in patch for m in ("diff ", "@@", "+++", "---", "Index:")):
        return None
    return patch


def _apply_patch(container: str, path_in_container: str, timeout: int = 120) -> bool:
    code, out = _run(
        ["docker", "exec", "-u", "root", container, "bash", "-c",
         f"cd /testbed && (git apply --whitespace=fix {path_in_container} 2>/dev/null "
         f"|| patch --fuzz=5 -p1 -i {path_in_container} >/dev/null 2>&1)"],
        timeout=timeout,
    )
    if code != 0:
        logger.warning("apply %s failed: %s", path_in_container, out[-300:])
    return code == 0


def _grade_swe(gt: dict, patch: str) -> float:
    tests_f2p = list(gt.get("FAIL_TO_PASS") or [])
    tests_p2p = list(gt.get("PASS_TO_PASS") or [])
    all_tests = tests_f2p + tests_p2p
    image = gt.get("image")
    if not all_tests or not image:
        return 0.0

    container = f"agentrl-grade-{uuid.uuid4().hex[:12]}"
    tmpdir = tempfile.mkdtemp(prefix="swe-grade-")
    model_patch_path = f"{tmpdir}/model.patch"
    test_patch_path = f"{tmpdir}/test.patch"
    with open(model_patch_path, "w") as f:
        f.write(patch)
    with open(test_patch_path, "w") as f:
        f.write(gt.get("test_patch") or "")

    try:
        code, out = _run(["docker", "run", "-d", "--name", container, image, "sleep", "infinity"], timeout=900)
        if code != 0:
            logger.warning("docker run failed for %s: %s", gt.get("instance_id"), out[-300:])
            return 0.0
        if _run(["docker", "cp", test_patch_path, f"{container}:/tmp/test.patch"], 120)[0] != 0:
            return 0.0
        if _run(["docker", "cp", model_patch_path, f"{container}:/tmp/model.patch"], 120)[0] != 0:
            return 0.0
        # swe-bench 官方顺序：先 test_patch，再 model patch
        if not _apply_patch(container, "/tmp/test.patch") or not _apply_patch(container, "/tmp/model.patch"):
            return 0.0

        node_ids = " ".join(f'"{t}"' for t in all_tests)
        _, out = _run(
            ["docker", "exec", "-u", "root", container, "bash", "-c",
             f"cd /testbed && python -m pytest -v --tb=no -q {node_ids} 2>&1 | tail -n 4000"],
            timeout=1200,
        )
        status = {}
        for line in out.splitlines():
            m = re.match(r"^(.+?)\s+(PASSED|FAILED|ERROR|XFAIL|XPASS)\s*$", line.strip())
            if m:
                status[re.sub(r"\[.*\]$", "", m.group(1).strip())] = m.group(2)

        def passed(t: str) -> bool:
            return status.get(re.sub(r"\[.*\]$", "", t)) in ("PASSED", "XPASS")

        f2p_ok = sum(1 for t in tests_f2p if passed(t))
        p2p_ok = sum(1 for t in tests_p2p if passed(t))
        score = (f2p_ok + p2p_ok) / len(all_tests)
        logger.info("graded %s: f2p %d/%d p2p %d/%d -> %.3f", gt.get("instance_id"),
                    f2p_ok, len(tests_f2p), p2p_ok, len(tests_p2p), score)
        return score
    finally:
        _run(["docker", "rm", "-f", container], timeout=60)
        shutil.rmtree(tmpdir, ignore_errors=True)


def _swe_score(solution_str: str, ground_truth: Any) -> dict:
    patch = _extract_patch(solution_str or "")
    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth or {})
    except (json.JSONDecodeError, TypeError):
        return {"score": 0.0, "acc": False, "pred": None, "pass_rate": 0.0}
    if not patch:
        return {"score": 0.0, "acc": False, "pred": None, "pass_rate": 0.0}
    key = (gt.get("image_digest") or gt.get("image") or "", hashlib.sha256(patch.encode()).hexdigest())
    if key not in _GRADE_CACHE:
        try:
            _GRADE_CACHE[key] = _grade_swe(gt, patch)
        except Exception as e:  # 评测异常一律 0 分，不拖垮训练
            logger.warning("grading failed: %s", e)
            _GRADE_CACHE[key] = 0.0
    score = _GRADE_CACHE[key]
    return {"score": score, "acc": score >= 1.0, "pred": patch, "pass_rate": score}

# ── code（test_cases stdio 格式）判分 ──────────────────────────


def _extract_final_code(solution_str: str) -> Optional[str]:
    matches = CODE_BLOCK_RE.findall(solution_str)
    return matches[-1].strip() if matches else None


def _execute_code_stdio(code: str, input_str: str, timeout: int = 10) -> tuple[bool, str]:
    fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="rl_eval_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)
        result = subprocess.run(
            ["python3", tmp_path], capture_output=True, text=True, timeout=timeout,
            input=input_str, env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        return result.returncode == 0, result.stdout.strip()
    except (subprocess.TimeoutExpired, Exception):
        return False, ""
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _code_stdio_score(solution_str: str, ground_truth: dict, num_turns: int) -> dict:
    test_cases = ground_truth.get("test_cases", []) if isinstance(ground_truth, dict) else []
    final_code = _extract_final_code(solution_str)
    if final_code is None:
        return {"score": float(MIN_SCORE), "acc": False, "pred": None, "num_turns": num_turns, "pass_rate": 0.0}

    passed = 0
    for tc in test_cases:
        success, output = _execute_code_stdio(final_code, tc.get("input", ""))
        if success and output == tc.get("expected_output", "").strip():
            passed += 1
    total = len(test_cases)
    pass_rate = passed / total if total > 0 else 0.0
    acc = (passed == total and total > 0)
    base_score = pass_rate if total > 0 else -1.0

    if num_turns <= 1 and not acc:
        base_score -= ANTI_HACK_PENALTY
    if num_turns > MAX_TURNS and not acc:
        base_score = max(MIN_SCORE, base_score - (num_turns - MAX_TURNS) * OVERLONG_PENALTY_PER_TURN)
    if acc and num_turns <= 3:
        base_score = min(MAX_SCORE, base_score + EFFICIENCY_BONUS_PER_TURN * (3 - num_turns))

    return {"score": float(base_score), "acc": acc, "pred": final_code, "num_turns": num_turns, "pass_rate": pass_rate}


# ── 统一入口 ───────────────────────────────────────────────────

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict[str, Any]] = None,
) -> dict:
    extra_info = extra_info or {}
    num_turns = int(extra_info.get("num_turns", 0))
    ds = (data_source or "").lower()

    if ds == "swe_gym":
        result = _swe_score(solution_str, ground_truth)
        result["num_turns"] = num_turns
        return result

    if "code" in ds or ds == "apps":
        if isinstance(ground_truth, str):
            try:
                gt = json.loads(ground_truth)
            except (json.JSONDecodeError, TypeError):
                gt = None
        else:
            gt = ground_truth
        if isinstance(gt, dict) and "test_cases" in gt:
            return _code_stdio_score(solution_str, gt, num_turns)
        # taco/leetcode 等 entry_point/test_code 格式 → verl 内置 code_math
        result = code_math.compute_score(solution_str, ground_truth)
        if result.get("score", 0.0) < 0:
            tool_call_reward = (num_turns - 2) / 2 * 0.1
            result["score"] = float(min(-0.6, result["score"] + tool_call_reward))
        result["num_turns"] = num_turns
        return result

    # math / science → \\boxed{} 严格匹配（demystify 同款）
    result = math_dapo.compute_score(solution_str=solution_str, ground_truth=ground_truth, strict_box_verify=True)
    if result.get("score", 0.0) < 0:
        tool_call_reward = (num_turns - 2) / 2 * 0.1
        result["score"] = float(min(-0.6, result["score"] + tool_call_reward))
    result["num_turns"] = num_turns
    return result
