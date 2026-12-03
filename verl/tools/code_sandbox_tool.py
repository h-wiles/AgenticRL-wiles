# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
A local subprocess-based Python code execution sandbox tool.

Replaces the remote SandboxFusion API with a simple subprocess runner,
writing code to a temporary file and executing it with a timeout.
Uses the same Ray ExecutionWorker pool pattern as SandboxFusionTool
for concurrency control and rate limiting.
"""

import logging
import os
import re
import subprocess
import tempfile
from typing import Any, Optional
from uuid import uuid4

from .base_tool import BaseTool
from .sandbox_fusion_tools import ExecutionWorker, PoolMode, init_execution_pool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)


def _execute_code_subprocess(code: str, timeout: int) -> dict:
    """Execute Python code in a subprocess with a timeout.

    Writes code to a temp file to avoid shell injection issues.

    Args:
        code: The Python source code to execute.
        timeout: Maximum execution time in seconds.

    Returns:
        dict with keys: stdout, stderr, return_code, timed_out, exception.
    """
    fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="code_sandbox_")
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
        return {
            "stdout": result.stdout or "",
            "stderr": result.stderr or "",
            "return_code": result.returncode,
            "timed_out": False,
            "exception": None,
        }
    except subprocess.TimeoutExpired as e:
        return {
            "stdout": e.stdout or "",
            "stderr": e.stderr or "",
            "return_code": -1,
            "timed_out": True,
            "exception": f"TimeoutExpired: code exceeded {timeout}s limit",
        }
    except Exception as e:
        return {
            "stdout": "",
            "stderr": str(e),
            "return_code": -1,
            "timed_out": False,
            "exception": str(e),
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


class CodeSandboxTool(BaseTool):
    """A local subprocess-based Python code execution sandbox.

    Executes Python code in an isolated subprocess and returns
    stdout/stderr as the tool response. Uses Ray's ExecutionWorker
    pool for concurrency control and rate limiting (same pattern
    as SandboxFusionTool).

    Config keys:
        num_workers (int): Max concurrent executions. Default 64.
        rate_limit (int): Global rate limit. Default 64.
        enable_global_rate_limit (bool): Whether to rate-limit. Default True.
        default_timeout (int): Seconds per execution. Default 30.
        default_language (str): Language for schema display. Default "python".
        memory_limit_mb (int): Not enforced, for logging only. Default 512.
        type (str): Tool type, "native" required.
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)

        self._instance_dict: dict[str, dict[str, Any]] = {}

        # Execution pool configuration
        num_workers = config.get("num_workers", 64)
        enable_global_rate_limit = config.get("enable_global_rate_limit", True)
        rate_limit = config.get("rate_limit", 64)

        self.execution_pool = init_execution_pool(
            num_workers=num_workers,
            enable_global_rate_limit=enable_global_rate_limit,
            rate_limit=rate_limit,
            mode=PoolMode.ThreadMode,
        )

        self.default_timeout = config.get("default_timeout", 30)
        self.default_language = config.get("default_language", "python")
        self.memory_limit_mb = config.get("memory_limit_mb", 512)

        # Pattern to extract code from markdown blocks
        self.code_pattern = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self, instance_id: Optional[str] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        """Initialize per-trajectory state."""
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {
            "response": "",
            "ground_truth": kwargs.get("ground_truth"),
            "reward": [],
        }
        return instance_id, ToolResponse()

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        """Execute Python code and return execution output.

        Args:
            instance_id: The trajectory ID.
            parameters: Must contain "code" (str). Optionally: "timeout" (int).

        Returns:
            (ToolResponse with execution logs, 0.0, {})
        """
        code = parameters.get("code", "")
        timeout = parameters.get("timeout", self.default_timeout)

        # Extract code from markdown blocks if present
        matches = self.code_pattern.findall(code)
        if matches:
            code = matches[-1].strip()
        else:
            code = code.strip()

        if not code:
            return (
                ToolResponse(text="[ERROR] No code provided to execute."),
                0.0,
                {},
            )

        # Auto-append print() to the last expression line for convenience
        lines = code.split("\n")
        for i in range(len(lines) - 1, -1, -1):
            stripped = lines[i].strip()
            if stripped == "" or stripped.startswith("#"):
                continue
            if not stripped.startswith(("print(", "return ", "def ", "class ",
                                         "if ", "for ", "while ", "try:", "with ",
                                         "import ", "from ")):
                # Wrap bare expression in print()
                indent = len(lines[i]) - len(lines[i].lstrip())
                lines[i] = " " * indent + f"print({stripped})"
            break
        code = "\n".join(lines)

        # Execute via Ray pool (same pattern as SandboxFusionTool)
        try:
            result = await self.execution_pool.execute.remote(
                _execute_code_subprocess, code, timeout
            )
        except Exception as e:
            logger.error(f"Execution pool error for instance {instance_id}: {e}")
            return (
                ToolResponse(text=f"[ERROR] Sandbox execution failed: {e}"),
                0.0,
                {},
            )

        # Build human-readable output
        output_parts = []
        if result["stdout"]:
            output_parts.append(f"[stdout]\n{result['stdout'].rstrip()}")
        if result["stderr"]:
            output_parts.append(f"[stderr]\n{result['stderr'].rstrip()}")
        if result["timed_out"]:
            output_parts.append(f"[ERROR] Code execution timed out after {timeout}s")
        elif result["return_code"] != 0:
            output_parts.append(f"[ERROR] Exit code: {result['return_code']}")
        if result.get("exception"):
            output_parts.append(f"[ERROR] {result['exception']}")
        if not output_parts:
            output_parts.append("[stdout]\n(no output)")

        output_text = "\n\n".join(output_parts)

        # Store for calc_reward
        if instance_id in self._instance_dict:
            self._instance_dict[instance_id]["response"] = output_text

        return ToolResponse(text=output_text), 0.0, {}

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        """Return cumulative per-trajectory reward (unused; reward comes from compute_score)."""
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        """Clean up per-trajectory state."""
        self._instance_dict.pop(instance_id, None)
