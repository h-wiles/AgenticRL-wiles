#!/usr/bin/env python3
"""代码基准评测：HumanEval / MBPP / LiveCodeBench（pass@1，greedy）。

用 vLLM 离线加载合并后的模型，对每个 benchmark 的 prompt 生成一条补全，
本地子进程执行判分（与训练判分同一套执行语义，无外部服务依赖）：

- humaneval：prompt 是函数签名桩，补全函数体；check(candidate) 断言跑通即过
- mbpp：prompt 是文字描述，提取代码块；test_imports + 断言列表跑通即过
- livecodebench：prompt 是题目描述，提取代码块；按 stdio 逐对 (input, output) 比对

用法（在 GPU 训练机上）：
    python3 scripts/eval_code.py --model checkpoints/sft-merged \
        --benchmarks humaneval,mbpp,livecodebench
"""
import argparse
import json
import os
import re
import subprocess
import tempfile

CODE_BLOCK_RE = re.compile(r"```(?:python)?[ \t]*\r?\n(.*?)```", re.DOTALL)


def extract_code(completion: str, default: str) -> str:
    """优先取最后一个 python 代码块；否则原样返回（保留缩进，仅去尾部空白）。

    humaneval 的补全是函数体片段，缩进必须保留；mbpp/lcb 通常是完整程序。
    """
    blocks = CODE_BLOCK_RE.findall(completion)
    if blocks:
        return blocks[-1].strip()
    return (completion if completion else default).rstrip()


def run_script(script: str, timeout: int = 30) -> tuple[bool, str]:
    fd, tmp = tempfile.mkstemp(suffix=".py", prefix="eval_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(script)
        r = subprocess.run(["python3", tmp], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr).strip()[-500:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(tmp)


def grade_humaneval(completion: str, row: dict) -> bool:
    code = extract_code(completion, completion)
    script = row["prompt"] + code + "\n" + row["test"] + f"\ncheck({row['entry_point']})"
    ok, _ = run_script(script)
    return ok


def _to_list(v):
    """pandas 读 parquet 后 list 列可能是 numpy array，统一转 python list。"""
    if v is None:
        return []
    if hasattr(v, "tolist"):
        v = v.tolist()
    return list(v)


def grade_mbpp(completion: str, row: dict) -> bool:
    code = extract_code(completion, "")
    if not code:
        return False
    imports = "\n".join(_to_list(row.get("test_imports")))
    asserts = "\n".join(_to_list(row.get("test_list")))
    ok, _ = run_script(f"{imports}\n{code}\n{asserts}")
    return ok


def grade_lcb(completion: str, row: dict) -> bool:
    code = extract_code(completion, "")
    if not code:
        return False
    gt = json.loads(row["reward_model"])["ground_truth"]
    for inp, expected in zip(gt["inputs"], gt["outputs"]):
        fd, tmp = tempfile.mkstemp(suffix=".py", prefix="eval_lcb_")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(code)
            r = subprocess.run(["python3", tmp], capture_output=True, text=True,
                               timeout=10, input=str(inp))
        except subprocess.TimeoutExpired:
            return False
        finally:
            os.unlink(tmp)
        if r.returncode != 0 or r.stdout.strip() != str(expected).strip():
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="合并后模型路径")
    parser.add_argument("--benchmarks", default="humaneval,mbpp,livecodebench")
    parser.add_argument("--data-dir", default="dataset/eval")
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()

    import pandas as pd
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size, dtype="bfloat16")
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)

    suites = {
        "humaneval": ("humaneval/test-00000-of-00001.parquet", "prompt", grade_humaneval),
        "mbpp": ("mbpp/test-00000-of-00001.parquet", "prompt", grade_mbpp),
        "livecodebench": ("livecodebench/lcb_v6_2502_2505.parquet", "problem", grade_lcb),
    }
    for name in args.benchmarks.split(","):
        name = name.strip()
        path, prompt_key, grader = suites[name]
        df = pd.read_parquet(os.path.join(args.data_dir, path))
        prompts = df[prompt_key].tolist()
        outputs = llm.generate(prompts, params)
        completions = [o.outputs[0].text for o in outputs]

        passed, total = 0, len(df)
        for completion, row in zip(completions, df.to_dict("records")):
            try:
                if grader(completion, row):
                    passed += 1
            except Exception:
                pass
        print(f"{name}: pass@{1} = {passed}/{total} = {passed / total:.4f}")


if __name__ == "__main__":
    main()
