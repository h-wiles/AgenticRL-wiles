"""SWE RL 奖励函数：解析 submit 工具里的 patch → Docker 容器内跑测试 → 通过率。

流程（swe-bench 官方评测语义）：
1. 从 solution_str 解析最后的 <parameter=patch>（submit 工具参数随 XML 渲染进文本）
2. 用任务镜像起一次性容器（repo 在 /testbed，base_commit 状态）
3. 依次 apply test_patch、model patch（git apply --whitespace=fix，失败回退 patch -p1 --fuzz=5）
4. 一条 pytest 命令跑全部 FAIL_TO_PASS + PASS_TO_PASS，按 -v 输出逐测试判定
5. 得分 = (F2P 通过 + P2P 通过) / 测试总数

要求训练节点有 Docker 且可拉取 swe-bench 镜像（任务 ground_truth 里的 image 字段）。
相同 patch 会命中进程内缓存，同一题 8 条采样轨迹可省掉大量重复评测。
"""
import hashlib
import json
import logging
import re
import subprocess
import tempfile
import uuid

logger = logging.getLogger(__name__)
logger.setLevel("WARNING")

_GRADE_CACHE: dict[tuple[str, str], float] = {}


def _run(cmd: list[str], timeout: int = 600) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return -1, f"(timed out after {timeout}s)"
    except FileNotFoundError:
        return -1, "docker not found on this machine"


def _extract_patch(solution_str: str) -> str | None:
    """从生成文本里取最后一个 submit 的 patch 参数；回退到 ```diff 代码块。"""
    blocks = re.findall(r"<parameter=patch>(.*?)</parameter>", solution_str, re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```(?:diff)?[ \t]*\r?\n(.*?)```", solution_str, re.DOTALL)
    if not blocks:
        return None
    patch = blocks[-1]
    patch = (
        patch.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        .replace("&quot;", '"').replace("&#39;", "'").replace("&apos;", "'")
    )
    patch = patch.strip()
    if not patch or not any(marker in patch for marker in ("diff ", "@@", "+++", "---", "Index:")):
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


def _grade(gt: dict, patch: str) -> float:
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
        if not _apply_patch(container, "/tmp/test.patch"):
            return 0.0
        if not _apply_patch(container, "/tmp/model.patch"):
            return 0.0

        # 一条命令跑完所有测试，按 -v 输出逐条判定
        node_ids = " ".join(f'"{t}"' for t in all_tests)
        code, out = _run(
            ["docker", "exec", "-u", "root", container, "bash", "-c",
             f"cd /testbed && python -m pytest -v --tb=no -q {node_ids} 2>&1 | tail -n 4000"],
            timeout=1200,
        )

        status = {}
        for line in out.splitlines():
            m = re.match(r"^(.+?)\s+(PASSED|FAILED|ERROR|XFAIL|XPASS)\s*$", line.strip())
            if m:
                nodeid = re.sub(r"\[.*\]$", "", m.group(1).strip())  # 去掉参数化后缀
                status[nodeid] = m.group(2)

        def passed(t: str) -> bool:
            nodeid = re.sub(r"\[.*\]$", "", t)
            return status.get(nodeid) in ("PASSED", "XPASS")

        f2p_ok = sum(1 for t in tests_f2p if passed(t))
        p2p_ok = sum(1 for t in tests_p2p if passed(t))
        score = (f2p_ok + p2p_ok) / len(all_tests)
        logger.info("graded %s: f2p %d/%d p2p %d/%d -> %.3f", gt.get("instance_id"),
                    f2p_ok, len(tests_f2p), p2p_ok, len(tests_p2p), score)
        return score
    finally:
        _run(["docker", "rm", "-f", container], timeout=60)
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def compute_score(data_source: str, solution_str: str, ground_truth, extra_info) -> float:
    """verl 0.10.0 custom_reward_function 入口（legacy naive/dapo manager 调用约定）。"""
    if data_source != "swe_gym":
        return 0.0

    patch = _extract_patch(solution_str or "")
    if not patch:
        return 0.0

    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth or {})
    except (json.JSONDecodeError, TypeError):
        return 0.0

    key = (gt.get("image_digest") or gt.get("image") or "", hashlib.sha256(patch.encode()).hexdigest())
    if key in _GRADE_CACHE:
        return _GRADE_CACHE[key]

    try:
        score = _grade(gt, patch)
    except Exception as e:  # 评测异常一律 0 分，不拖垮训练
        logger.warning("grading failed: %s", e)
        score = 0.0

    _GRADE_CACHE[key] = score
    return score
