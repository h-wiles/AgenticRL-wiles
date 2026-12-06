"""SWE agent 工具 schema 定义（唯一来源，供工具注册 / SFT 数据构建共用）。

保持与 OpenHands 的 execute_bash / str_replace_editor 参数名一致，
SFT 数据（swe_zero）与 RL rollout 使用同一套 schema。
"""

EXECUTE_BASH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "execute_bash",
        "description": (
            "Execute a bash command in the repository environment at /testbed. "
            "Use this to explore the repo, run tests, and reproduce the issue. "
            "The command runs with a working directory of /testbed. "
            "Never run commands that are destructive to the environment or that hang indefinitely."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run in /testbed."},
                "timeout": {
                    "type": "integer",
                    "description": "Optional timeout in seconds (default 300, max 600).",
                },
            },
            "required": ["command"],
        },
    },
}

STR_REPLACE_EDITOR_SCHEMA = {
    "type": "function",
    "function": {
        "name": "str_replace_editor",
        "description": (
            "Custom editing tool for viewing, creating and editing files in /testbed.\n"
            "State is persistent across calls.\n"
            "- view: view a file (line-numbered) or directory listing\n"
            "- create: create a new file with the given content\n"
            "- str_replace: replace a unique old_str with new_str in a file\n"
            "- insert: insert new_str after the given line number\n"
            "- undo_edit: revert the last edit to a file\n"
            "Use view first to inspect the file, then edit it. "
            "When editing text, ensure you preserve the exact indentation (tabs/spaces) as it appears before."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
                    "description": "The editor command to run.",
                },
                "path": {
                    "type": "string",
                    "description": "Absolute path to file or directory within /testbed, e.g. /testbed/src/foo.py.",
                },
                "file_text": {
                    "type": "string",
                    "description": "Required for create: the full content of the new file.",
                },
                "view_range": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional for view: [start_line, end_line] (1-indexed, inclusive).",
                },
                "old_str": {
                    "type": "string",
                    "description": "Required for str_replace: the exact text to replace.",
                },
                "new_str": {
                    "type": "string",
                    "description": "Required for str_replace/insert: the replacement text.",
                },
                "insert_line": {
                    "type": "integer",
                    "description": "Required for insert: insert new_str after this line number.",
                },
            },
            "required": ["command", "path"],
        },
    },
}

SUBMIT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "submit",
        "description": (
            "Submit your final patch when you are confident the issue is resolved. "
            "The patch must be the full git diff of your changes to /testbed "
            "(run `cd /testbed && git diff` to get it). After calling submit you must "
            "stop using tools and end the conversation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": "The complete git diff of all your changes (unified diff format).",
                },
            },
            "required": ["patch"],
        },
    },
}
