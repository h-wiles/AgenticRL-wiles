#!/bin/bash
# 下载 Qwen/Qwen3.5-9B 全部文件到 models/Qwen3.5-9B/（curl 断点续传 + 重试）
set -u
BASE="https://hf-mirror.com/Qwen/Qwen3.5-9B/resolve/main"
DEST="models/Qwen3.5-9B"
mkdir -p "$DEST"

FILES=(
  "config.json"
  "chat_template.jinja"
  "merges.txt"
  "vocab.json"
  "tokenizer.json"
  "tokenizer_config.json"
  "preprocessor_config.json"
  "video_preprocessor_config.json"
  "model.safetensors.index.json"
  "model.safetensors-00001-of-00004.safetensors"
  "model.safetensors-00002-of-00004.safetensors"
  "model.safetensors-00003-of-00004.safetensors"
  "model.safetensors-00004-of-00004.safetensors"
  "README.md"
  "LICENSE"
)

for f in "${FILES[@]}"; do
  echo "===== $f ====="
  for i in $(seq 1 200); do
    if [ -f "$DEST/$f" ]; then
      sz=$(stat -f%z "$DEST/$f" 2>/dev/null || stat -c%s "$DEST/$f" 2>/dev/null || echo 0)
    else
      sz=0
    fi
    curl -sSL -f -C - -o "$DEST/$f" "$BASE/$f" && break
    echo "  retry $i (resume from $sz bytes)..."
    sleep 2
  done
done
echo ""
echo "===== ALL DONE ====="
ls -la "$DEST"
echo ""
echo "总大小: $(du -sh "$DEST" | cut -f1)"
