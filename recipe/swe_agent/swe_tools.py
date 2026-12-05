"""SWE agent 工具：execute_bash + str_replace_editor（verl 0.10.0 BaseTool）。

容器生命周期：
- 每个 rollout 轨迹（agent_data.request_id 唯一）懒启动一个 Docker 容器
  （swe-bench 镜像，repo 在 /testbed），全程复用，轨迹结束由
  SweAgentLoop 调用 cleanup_trajectory 销毁。
- 工具状态按 request_id 隔离，同一 worker 内多轨迹并发安全。
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from recipe.swe_agent.tool_schemas import EXECUTE_BASH_SCHEMA, STR_REPLACE_EDITOR_SCHEMA

logger = logging.getLogger(__name__)
logger.setLevel("WARNING")

# request_id -> {"name": container_name, "instance_id": str}
_CONTAINERS: dict[str, dict[str, str]] = {}
_LOCKS: dict[str, asyncio.Lock] = {}


def _lock(request_id: str) -> asyncio.Lock:
    if request_id not in _LOCKS:
        _LOCKS[request_id] = asyncio.Lock()
    return _LOCKS[request_id]


async def _run(cmd: list[str], stdin: str | None = None, timeout: float = 300.0) -> tuple[int, str]:
    """Run a subprocess with timeout; return (exit_code, combined_output)."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE if stdin is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(stdin.encode() if stdin else None), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return -1, f"(timed out after {timeout:.0f}s)"
    return proc.returncode or 0, (out or b"").decode("utf-8", errors="replace")


async def _ensure_container(request_id: str, task: dict[str, Any]) -> str:
    """Lazily create the trajectory's Docker container; returns container name."""
    async with _lock(request_id):
        if request_id in _CONTAINERS:
            return _CONTAINERS[request_id]["name"]
        image = task.get("image")
        if not image:
            raise RuntimeError(f"task has no docker image: {task.get('instance_id')}")
        name = f"agentrl-swe-{request_id[:12]}"
        code, out = await _run(["docker", "run", "-d", "--name", name, image, "sleep", "infinity"], timeout=120.0)
        if code != 0:
            raise RuntimeError(f"docker run failed: {out[-500:]}")
        _CONTAINERS[request_id] = {"name": name, "instance_id": task.get("instance_id", "")}
        logger.info("started container %s for %s", name, task.get("instance_id"))
        return name


async def cleanup_trajectory(agent_data: Any) -> None:
    """Kill the trajectory's container (called by SweAgentLoop at trajectory end)."""
    request_id = getattr(agent_data, "request_id", None)
    if not request_id:
        return
    async with _lock(request_id):
        state = _CONTAINERS.pop(request_id, None)
    if state:
        await _run(["docker", "rm", "-f", state["name"]], timeout=60.0)
        logger.info("removed container %s", state["name"])


def _task_from_agent_data(agent_data: Any) -> dict[str, Any]:
    task = getattr(agent_data, "extra_fields", {}).get("task")
    if not task:
        raise RuntimeError(
            "no task metadata on agent_data.extra_fields['task'] — make sure the data "
            "row uses agent_name='swe_agent' so SweAgentLoop injects it."
        )
    return task


class ExecuteBashTool(BaseTool):
    """Run bash commands inside the trajectory's swe-bench container."""

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema.model_validate(EXECUTE_BASH_SCHEMA)

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        try:
            task = _task_from_agent_data(agent_data)
            container = await _ensure_container(agent_data.request_id, task)
        except Exception as e:
            return ToolResponse(text=f"Error: {e}"), 0.0, {}

        command = str(parameters.get("command", ""))
        if not command.strip():
            return ToolResponse(text="Error: empty command."), 0.0, {}

        timeout = max(1, min(int(parameters.get("timeout") or self.config.get("timeout", 300)), 600))
        max_chars = int(self.config.get("max_output_chars", 30000))

        code, out = await _run(
            ["docker", "exec", "-i", "-u", "root", container, "bash", "-c", "cd /testbed && bash -s"],
            stdin=command,
            timeout=timeout,
        )
        if len(out) > max_chars:
            out = out[:max_chars] + f"\n...(truncated, {len(out) - max_chars} more chars)"
        return ToolResponse(text=out or "(no output)"), 0.0, {}


# ---------------------------------------------------------------------------
# str_replace_editor 编辑器内核（在容器内以 python3 -c 运行，参数经 stdin 传入）
# 语义与 OpenHands 的 str_replace_editor 保持一致。
# ---------------------------------------------------------------------------
_EDITOR_SCRIPT = r"""
import json, os, sys

TESTBED = "/testbed"
STATE_FILE = "/root/.str_replace_editor_state.json"
MAX_VIEW = 500

def err(msg):
    print(json.dumps({"output": "", "error": msg}))
    sys.exit(0)

def safe_path(path):
    p = os.path.abspath(os.path.join(TESTBED, path.lstrip("/")))
    if p != TESTBED and not p.startswith(TESTBED + "/"):
        err(f"Invalid path: {path!r} must stay inside /testbed")
    return p

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {}

def save_state(s):
    with open(STATE_FILE, "w") as f:
        json.dump(s, f)

def view(path, view_range=None):
    p = safe_path(path)
    if os.path.isdir(p):
        lines = []
        for root, dirs, files in os.walk(p):
            depth = root[len(p):].count(os.sep)
            if depth >= 2:
                dirs[:] = []
                continue
            rel = os.path.relpath(root, p)
            prefix = "" if rel == "." else rel + "/"
            for name in sorted(files)[:50]:
                lines.append(prefix + name)
            if len(lines) >= 300:
                lines.append("...(truncated)")
                break
        return "\n".join(lines) or "(empty directory)"
    if not os.path.isfile(p):
        err(f"File not found: {path}")
    with open(p) as f:
        content = f.readlines()
    start, end = 1, len(content)
    if view_range:
        if len(view_range) != 2:
            err("view_range must be [start, end]")
        start, end = int(view_range[0]), int(view_range[1])
    start = max(1, min(start, len(content)))
    end = max(start, min(end, len(content)))
    numbered = [f"{i:6d}\t{content[i-1].rstrip()}" for i in range(start, end + 1)]
    if len(numbered) > MAX_VIEW:
        numbered = numbered[:MAX_VIEW] + [f"...(showing first {MAX_VIEW} of {end - start + 1} lines)"]
    return "".join(l + "\n" for l in numbered)

def read_file(p):
    if not os.path.isfile(p):
        err(f"File not found: {p}")
    with open(p) as f:
        return f.read()

def create(path, file_text):
    p = safe_path(path)
    if os.path.exists(p):
        err(f"File already exists: {path}")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(file_text)
    return f"File created successfully at: {path}"

def str_replace(path, old_str, new_str):
    p = safe_path(path)
    content = read_file(p)
    if old_str == "":
        err("old_str must not be empty")
    count = content.count(old_str)
    if count == 0:
        err("old_str not found in file (check exact whitespace/indentation)")
    if count > 1:
        err(f"old_str is not unique ({count} occurrences); include more context")
    state = load_state()
    state[p] = content
    save_state(state)
    with open(p, "w") as f:
        f.write(content.replace(old_str, new_str))
    return f"The file {path} has been updated."

def insert(path, insert_line, new_str):
    p = safe_path(path)
    content = read_file(p)
    lines = content.splitlines(keepends=True)
    if not (1 <= int(insert_line) <= len(lines)):
        err(f"Invalid insert_line {insert_line}: file has {len(lines)} lines")
    state = load_state()
    state[p] = content
    save_state(state)
    text = new_str if new_str.endswith("\n") else new_str + "\n"
    lines.insert(int(insert_line), text)
    with open(p, "w") as f:
        f.write("".join(lines))
    return f"The file {path} has been updated."

def undo_edit(path):
    p = safe_path(path)
    state = load_state()
    if p not in state:
        err(f"No previous edit to undo for {path}")
    with open(p, "w") as f:
        f.write(state.pop(p))
    save_state(state)
    return f"Last edit to {path} undone successfully."

def main():
    try:
        req = json.loads(sys.stdin.read())
    except Exception:
        err("invalid JSON input")
    command = req.get("command")
    path = req.get("path", "")
    if command == "view":
        out = view(path, req.get("view_range"))
    elif command == "create":
        out = create(path, req.get("file_text", ""))
    elif command == "str_replace":
        out = str_replace(path, req.get("old_str", ""), req.get("new_str", ""))
    elif command == "insert":
        out = insert(path, req.get("insert_line"), req.get("new_str", ""))
    elif command == "undo_edit":
        out = undo_edit(path)
    else:
        err(f"Unknown command: {command}")
    print(json.dumps({"output": out, "error": None}))

if __name__ == "__main__":
    main()
"""


class StrReplaceEditorTool(BaseTool):
    """OpenHands 兼容的 str_replace_editor，运行在轨迹容器内，状态持久。"""

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema.model_validate(STR_REPLACE_EDITOR_SCHEMA)

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        try:
            task = _task_from_agent_data(agent_data)
            container = await _ensure_container(agent_data.request_id, task)
        except Exception as e:
            return ToolResponse(text=f"Error: {e}"), 0.0, {}

        payload = json.dumps(parameters)
        code, out = await _run(
            ["docker", "exec", "-i", "-u", "root", container, "python3", "-c", _EDITOR_SCRIPT],
            stdin=payload,
            timeout=60.0,
        )
        try:
            result = json.loads(out)
            text = result.get("error") or result.get("output") or "(no output)"
        except Exception:
            text = f"Error (editor returned non-JSON output): {out[-1000:]}"
        max_chars = int(self.config.get("max_output_chars", 20000))
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...(truncated)"
        return ToolResponse(text=text), 0.0, {}
