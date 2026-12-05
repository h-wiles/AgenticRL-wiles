#!/usr/bin/env python3
"""下载原始数据（CodeContests / LiveBench-ReasonFlux）到 data/ 目录。

走 hf-mirror 镜像 + curl 断点续传，与 scripts/download_qwen3.5_9b.sh 同一套约定。
原始数据经 preprocess_codecontests.py / build_code_rl_data.py 处理后得到训练数据。

用法：
    python data/download_data.py CodeContests_train
    python data/download_data.py LiveBench-ReasonFlux
"""
import os
import subprocess
import sys

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# repo -> 仓库内文件路径
DATASETS = {
    "CodeContests_train": "train/CodeContests_train.json",
    "LiveBench-ReasonFlux": "test/LiveBench-ReasonFlux.json",
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in DATASETS:
        print(__doc__)
        sys.exit(1)

    name = sys.argv[1]
    url = f"{MIRROR}/datasets/Gen-Verse/{name}/resolve/main/{DATASETS[name]}"
    out = os.path.join("data", f"{name}.json")

    subprocess.run(["curl", "-sSL", "-f", "-C", "-", "-o", out, url], check=True)
    print(f"downloaded {name} -> {out}")


if __name__ == "__main__":
    main()
