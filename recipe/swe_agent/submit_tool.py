"""submit 工具（FunctionTool）：模型提交最终 patch 用。

patch 作为工具参数会随 XML tool_call 渲染进生成文本，
reward 端从 solution_str 中解析最后的 <parameter=patch> 块完成判分，
因此 rollout 与 reward 之间无需共享状态。
"""
from verl.tools.function_tool import function_tool


@function_tool("submit")
def submit(patch: str) -> str:
    """Submit your final patch when you are confident the issue is resolved.

    Args:
        patch: The complete git diff of all your changes to /testbed (run `cd /testbed && git diff` to get it).
    """
    if not patch or not patch.strip():
        return "Error: empty patch — run `cd /testbed && git diff` and submit the full diff."
    return f"Patch received ({len(patch)} chars). Submission recorded — stop using tools and end the conversation now."
