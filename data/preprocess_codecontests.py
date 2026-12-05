#!/usr/bin/env python3
"""预处理原始 CodeContests 数据为 RL 数据构建脚本所需的 stdio 格式。

原始 Gen-Verse/CodeContests_train.json 的每道题包含全部测试用例；
本脚本将其裁剪为前 N 条并补充测试元信息（方法 / 时限），
输出 build_code_rl_data.py 的 load_codecontests() 直接读取的格式。

用法：
    python data/preprocess_codecontests.py \
        --input data/CodeContests_train.json \
        --output data/CodeContests_train.json   # 就地重写（与旧 notebook 一致）
"""
import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/CodeContests_train.json",
                        help="原始 CodeContests JSON（默认 data/CodeContests_train.json）")
    parser.add_argument("--output", default="data/CodeContests_train.json",
                        help="输出路径（默认与 --input 相同，就地重写）")
    parser.add_argument("--max-tests", type=int, default=8,
                        help="每道题保留的测试用例数（默认 8）")
    parser.add_argument("--time-limit", type=float, default=6.0,
                        help="test_time_limit 秒数（评测集 6，训练集 2）")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        raw = json.load(f)

    processed = [
        {
            "question": problem["question"],
            "test_method": "stdio",
            "test_time_limit": args.time_limit,
            "test_input": problem["test_input"][: args.max_tests],
            "test_output": problem["test_output"][: args.max_tests],
        }
        for problem in raw
    ]

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=2)

    print(f"preprocessed {len(processed)} problems -> {args.output}")


if __name__ == "__main__":
    main()
