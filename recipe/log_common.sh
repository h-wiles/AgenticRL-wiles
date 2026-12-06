#!/usr/bin/env bash
# ============================================================================
# log_common.sh — recipe 脚本自动日志公共库
#
# 在 recipe 脚本开头（shebang 之后）加一行：
#     source "$(dirname "$0")/log_common.sh"
#
# 之后脚本里所有输出（stdout + stderr，包括 set -x 的命令回显、Python 日志、
# 报错堆栈）都会同时出现在控制台和 log/<脚本名>.log 中。
#
# 特点：
#   - 自动生成、自动累加：同一脚本多次运行追加到同一个文件，每次运行有
#     分隔头（时间/命令/git/GPU 等）和分隔尾（退出码/耗时）
#   - 新增训练脚本只要加这一行 source，就自动拥有日志功能
#   - 退出码原样保留
#
# 环境变量：
#   LOG_DIR          日志目录（默认 <repo>/log）
#   LOG_TIMESTAMPED  1 = 每次运行单独文件 log/<脚本名>_<时间戳>.log
#                    默认 0 = 追加到 log/<脚本名>.log
# ============================================================================

# 防止重复初始化（脚本里多次 source 也安全）
if [ -n "${__RECIPE_LOGGING_ACTIVE:-}" ]; then
  return 0 2>/dev/null || true
fi
__RECIPE_LOGGING_ACTIVE=1

# 调用方脚本路径/名字（BASH_SOURCE[1] = source 本文件的那个脚本）
__recipe_script=${BASH_SOURCE[1]##*/}
__recipe_name=${__recipe_script%.sh}
__recipe_dir=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)
__recipe_log_dir=${LOG_DIR:-$(cd "$__recipe_dir/.." && pwd)/log}
mkdir -p "$__recipe_log_dir"

if [ "${LOG_TIMESTAMPED:-0}" = "1" ]; then
  __recipe_log_file="$__recipe_log_dir/${__recipe_name}_$(date +%F_%H%M%S).log"
else
  __recipe_log_file="$__recipe_log_dir/${__recipe_name}.log"
fi
ln -sfn "${__recipe_log_file##*/}" "$__recipe_log_dir/${__recipe_name}.latest.log" 2>/dev/null || true

# 后续所有 stdout/stderr：控制台 + 日志文件（追加）
exec > >(tee -a "$__recipe_log_file") 2>&1

# 让 Python 日志实时刷出；Ray worker 日志尽量回传主输出
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}
export RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-0}
export RAY_LOG_TO_STDERR=${RAY_LOG_TO_STDERR:-1}

{
  echo "=================================================================="
  echo "[recipe-log] start    : $(date '+%F %T %z')"
  echo "[recipe-log] script   : $__recipe_script"
  echo "[recipe-log] log file : $__recipe_log_file"
  echo "[recipe-log] cwd      : $PWD"
  echo "[recipe-log] python   : $(command -v python3 || true) ($(python3 -V 2>&1 || true))"
  if [ -n "${VIRTUAL_ENV:-}" ]; then
    echo "[recipe-log] venv     : $VIRTUAL_ENV"
  else
    echo "[recipe-log] venv     : (VIRTUAL_ENV 未设置——请确认已 source 项目 .venv/bin/activate)"
  fi
  if git -C "$__recipe_dir" rev-parse --git-dir >/dev/null 2>&1; then
    echo "[recipe-log] git      : $(git -C "$__recipe_dir" rev-parse --short HEAD) ($(git -C "$__recipe_dir" rev-parse --abbrev-ref HEAD))"
    git -C "$__recipe_dir" status --porcelain 2>/dev/null | sed 's/^/[git-dirty] /' || true
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /' || true
  fi
  echo "=================================================================="
}

__recipe_start_epoch=$(date +%s)

__recipe_log_finish() {
  local st=$?
  trap - EXIT
  {
    echo "=================================================================="
    echo "[recipe-log] exit code: $st"
    echo "[recipe-log] duration : $(( $(date +%s) - __recipe_start_epoch ))s"
    echo "[recipe-log] finish   : $(date '+%F %T %z')"
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /' || true
    fi
    # Ray 各 worker 的独立日志目录（本次运行启动过 Ray 才有）
    if [ -d /tmp/ray/session_latest/logs ]; then
      ln -sfn /tmp/ray/session_latest/logs "$__recipe_log_dir/${__recipe_name}.ray_logs" 2>/dev/null || true
      echo "[recipe-log] ray logs : $__recipe_log_dir/${__recipe_name}.ray_logs -> /tmp/ray/session_latest/logs"
    fi
    echo "=================================================================="
  }
  # 关闭输出并稍等，确保 tee 把最后一块写完
  exec 1>&- 2>&-
  sleep 0.2
  exit "$st"
}
trap __recipe_log_finish EXIT
