#!/usr/bin/env bash
# ============================================================================
# run_logged.sh — 运行命令，同时把全部输出写到控制台和 log/ 下的日志文件
#
# 用法:
#   bash recipe/run_logged.sh <名字> [--] <命令...>
#
# 示例:
#   bash recipe/run_logged.sh sft -- torchrun --nproc_per_node=4 -m verl.trainer.sft_trainer ...
#   bash recipe/run_logged.sh grpo -- python3 -m verl.trainer.main_ppo ...
#
# 生成文件:
#   log/<名字>_<YYYY-mm-dd_HHMMSS>.log   完整输出（stdout + stderr + 运行信息）
#   log/<名字>.latest.log                指向最近一次运行的软链
#
# 环境变量:
#   LOG_DIR   日志目录（默认 <repo>/log）
#   LOG_FILE  显式指定日志文件路径（追加写入）。recipe 脚本用它把“数据整合 +
#             训练/评测”多次命令写进同一个日志文件
#   LOG_TEE   0 = 只写文件不在控制台显示；默认 1（控制台 + 文件都有）
#
# 运行详情: 日志头部记录时间、主机、cwd、命令、Python/虚拟环境、git 提交与
# 未提交改动、GPU 信息；尾部记录退出码、耗时。Ray worker 的日志也尽量透传。
# ============================================================================
set -uo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOG_DIR=${LOG_DIR:-$REPO_ROOT/log}
mkdir -p "$LOG_DIR"

name=${1:-run}
shift || true
[ "${1:-}" = "--" ] && shift

if [ $# -eq 0 ]; then
  echo "usage: $0 <name> [--] <command...>" >&2
  exit 2
fi

ts=$(date +%F_%H%M%S)
if [ -n "${LOG_FILE:-}" ]; then
  logfile=$LOG_FILE
  mkdir -p "$(dirname "$logfile")"
else
  logfile="$LOG_DIR/${name}_${ts}.log"
fi
ln -sfn "$(basename "$logfile")" "$LOG_DIR/${name}.latest.log" 2>/dev/null || true

# 让 Python 日志实时刷出；Ray 不再合并重复日志，并把 worker 日志打到 stderr
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}
export RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-0}
export RAY_LOG_TO_STDERR=${RAY_LOG_TO_STDERR:-1}

tee_cmd() { if [ "${LOG_TEE:-1}" = "0" ]; then cat >>"$logfile"; else tee -a "$logfile"; fi; }

{
  echo "=================================================================="
  echo "[run_logged] start    : $(date '+%F %T %z')"
  echo "[run_logged] host     : $(hostname)"
  echo "[run_logged] cwd      : $PWD"
  echo "[run_logged] log file : $logfile"
  echo "[run_logged] command  : $*"
  echo "[run_logged] python   : $(command -v python3 || true) ($(python3 -V 2>&1 || true))"
  if [ -n "${VIRTUAL_ENV:-}" ]; then
    echo "[run_logged] venv     : $VIRTUAL_ENV"
  else
    echo "[run_logged] venv     : (VIRTUAL_ENV 未设置——请确认已 source 项目 .venv/bin/activate)"
  fi
  if git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1; then
    echo "[run_logged] git      : $(git -C "$REPO_ROOT" rev-parse --short HEAD) ($(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD))"
    git -C "$REPO_ROOT" status --porcelain 2>/dev/null | sed 's/^/[git-dirty] /' || true
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /' || true
  fi
  echo "=================================================================="
} | tee_cmd

on_signal() {
  echo "[run_logged] interrupted by signal" | tee_cmd
  exit 130
}
trap on_signal INT TERM

start_epoch=$(date +%s)

if [ "${LOG_TEE:-1}" = "0" ]; then
  "$@" >>"$logfile" 2>&1
  status=$?
else
  set -o pipefail
  "$@" 2>&1 | tee -a "$logfile"
  status=${PIPESTATUS[0]}
fi

end_epoch=$(date +%s)
{
  echo "=================================================================="
  echo "[run_logged] exit code: $status"
  echo "[run_logged] duration : $(( end_epoch - start_epoch ))s"
  echo "[run_logged] finish   : $(date '+%F %T %z')"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /' || true
  fi
  # Ray 各 worker 的独立日志目录（若本次运行启动了 Ray），软链到 log/ 便于排查
  if [ -d /tmp/ray/session_latest/logs ]; then
    ln -sfn /tmp/ray/session_latest/logs "$LOG_DIR/${name}_${ts}.ray_logs" 2>/dev/null || true
    echo "[run_logged] ray logs : $LOG_DIR/${name}_${ts}.ray_logs -> /tmp/ray/session_latest/logs"
  fi
  echo "=================================================================="
} | tee_cmd

exit $status
