# Copyright 2025 Open-AgentRL Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Function-tool implementation of the ``code_interpreter`` for verl >= 0.10.0.

This replaces the old ``BaseTool`` subclasses (``CodeSandboxTool`` /
``CustomSandboxFusionTool``) that verl 0.10.0 removed. The tool is registered
via ``@function_tool`` and wired into the rollout with::

    actor_rollout_ref.rollout.multi_turn.function_tool_path=recipe/code_agent/code_interpreter_tool.py

The model emits tool calls in the format selected by
``actor_rollout_ref.rollout.multi_turn.format`` (``qwen3_coder`` for Qwen3.5),
and this function is invoked with the parsed parameters.
"""

import os
import re
import subprocess
import tempfile

from verl.tools.function_tool import function_tool

# Execution timeout (seconds). This is a lightweight *local* subprocess
# sandbox: it is not a security boundary, only a way to run code and capture
# stdout/stderr. Do not expose it to untrusted code without OS-level isolation.
DEFAULT_TIMEOUT = 30.0

# Pattern to unwrap a ```python ... ``` markdown block if the model wraps code.
_CODE_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


def _execute_code(code: str, timeout: float) -> str:
    """Run ``code`` in a subprocess and return a formatted stdout/stderr string."""
    fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="code_interpreter_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)

        result = subprocess.run(
            ["python3", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

        parts = []
        if result.stdout:
            parts.append(f"[stdout]:\n{result.stdout.rstrip()}")
        if result.stderr:
            parts.append(f"[stderr]:\n{result.stderr.rstrip()}")
        if result.returncode != 0:
            parts.append(f"[return_code]: {result.returncode}")
        return "\n".join(parts) if parts else "[stdout]: (no output)"
    except subprocess.TimeoutExpired:
        return f"[stderr]: TimeoutExpired: code exceeded {timeout}s limit"
    except Exception as e:  # noqa: BLE001 - report any execution failure to the model
        return f"[stderr]: {e}"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@function_tool("code_interpreter")
def code_interpreter(code: str) -> str:
    """Execute Python code in a local subprocess and return stdout/stderr.

    Use this tool to test your code, verify logic with intermediate prints,
    check for errors, and debug issues before submitting your final answer.
    Always verify your solution with sample inputs before submitting.

    Args:
        code: The Python source code to execute. Include print() statements
            to inspect variables and verify correctness.
    """
    # Unwrap a markdown code block if present, then strip whitespace.
    matches = _CODE_BLOCK_RE.findall(code)
    if matches:
        code = matches[-1].strip()
    else:
        code = code.strip()

    if not code:
        return "[stderr]: No code provided to execute."

    # Convenience: auto-print the value of the last bare expression, so a
    # snippet like "1 + 1" actually returns "2" instead of nothing.
    lines = code.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not stripped.startswith(
            (
                "print(",
                "return ",
                "def ",
                "class ",
                "if ",
                "for ",
                "while ",
                "try:",
                "with ",
                "import ",
                "from ",
                "assert ",
                "raise ",
            )
        ):
            indent = len(lines[i]) - len(lines[i].lstrip())
            lines[i] = " " * indent + f"print({stripped})"
        break
    code = "\n".join(lines)

    return _execute_code(code, DEFAULT_TIMEOUT)


@function_tool("submit")
def submit(patch: str) -> str:
    """Submit your final patch when you are confident the issue is resolved.

    Args:
        patch: The complete git diff of all your changes to /testbed (run `cd /testbed && git diff` to get it).
    """
    if not patch or not patch.strip():
        return "Error: empty patch — run `cd /testbed && git diff` and submit the full diff."
    return f"Patch received ({len(patch)} chars). Submission recorded — stop using tools and end the conversation now."
