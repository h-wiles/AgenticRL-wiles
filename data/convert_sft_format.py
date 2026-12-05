#!/usr/bin/env python3
"""
Convert old implicit-markdown SFT data to verl 0.10.0 structured tool_calls.

The old format (from an earlier build_code_sft_data.py) embeds the Python code
inside the assistant message as a ```python ... ``` markdown block, relying on
an implicit tool call:

    {"role": "assistant", "content": "analysis...\n\n```python\n<code>\n```\n\nLet me test..."}
    {"role": "tool", "content": "<output>"}

The new format (matching Gen-Verse/Open-AgentRL-SFT-3K and verl 0.10.0's
tool_agent loop) uses the structured ``tool_calls`` field:

    {"role": "assistant", "content": "analysis...",
     "tool_calls": [{"type": "function",
                     "function": {"name": "code_interpreter",
                                  "arguments": {"code": "<code>"}}}]}
    {"role": "tool", "content": "<output>"}

Only assistant messages that are immediately followed by a ``tool`` message are
converted. The final assistant message (the submitted solution) is left as-is.

Usage:
    python data/convert_sft_format.py \
        --input dataset/sft/code_sft_2k.parquet \
        --output dataset/sft/code_sft_2k_toolcalls.parquet
"""

import argparse
import re

import pyarrow as pa
import pyarrow.parquet as pq

TOOL_NAME = "code_interpreter"
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def convert_messages(messages: list[dict]) -> list[dict]:
    """Rewrite implicit-markdown tool calls into structured ``tool_calls``."""
    new_messages = []
    n = len(messages)
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            new_messages.append(msg)
            continue

        # A tool call happens only when the *next* message is a tool reply.
        is_tool_call = (i + 1 < n) and (messages[i + 1].get("role") == "tool")
        content = msg.get("content") or ""
        if not is_tool_call or not content:
            new_messages.append(msg)
            continue

        match = _CODE_BLOCK_RE.search(content)
        if match is None:
            new_messages.append(msg)
            continue

        code = match.group(1).strip()
        analysis = content[: match.start()].strip()
        new_messages.append(
            {
                "role": "assistant",
                "content": analysis,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": TOOL_NAME,
                            "arguments": {"code": code},
                        },
                    }
                ],
            }
        )
    return new_messages


def main():
    parser = argparse.ArgumentParser(description="Convert SFT data to structured tool_calls format")
    parser.add_argument("--input", required=True, help="Input parquet (old implicit-markdown format)")
    parser.add_argument("--output", required=True, help="Output parquet (structured tool_calls)")
    args = parser.parse_args()

    table = pq.read_table(args.input)
    rows = table.to_pylist()

    converted = 0
    for row in rows:
        if "messages" in row:
            row["messages"] = convert_messages(row["messages"])
            converted += sum(1 for m in row["messages"] if m.get("tool_calls"))

    pq.write_table(pa.Table.from_pylist(rows), args.output)
    print(f"Converted {len(rows)} examples ({converted} tool-call messages) -> {args.output}")


if __name__ == "__main__":
    main()
