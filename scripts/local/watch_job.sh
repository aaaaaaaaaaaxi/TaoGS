#!/bin/bash
# Poll a TaoGS job until it leaves the queue, then print a short diagnosis.
#
# Usage: watch_job.sh JOB_ID LOG_PATH [LIMIT_SECONDS]
set -uo pipefail

JOB="${1:?job id}"
LOG="${2:?log path}"
LIMIT="${3:-2700}"
START=$(date +%s)

while true; do
  NOW=$(date +%s)
  if [[ $((NOW - START)) -ge "$LIMIT" ]]; then
    echo "=== 等待窗口结束，作业 $JOB 仍在观察中 $(date) ==="
    squeue -j "$JOB" -o "%.10i %.20j %.8T %.10M %R" 2>&1
    exit 1
  fi
  STATE=$(squeue -j "$JOB" -h -o "%T" 2>/dev/null | head -1)
  if [[ -z "$STATE" ]]; then
    echo "=== 作业 $JOB 已离开队列 $(date) ==="
    sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode -n 2>&1 | head -5
    echo "--- 日志关键行 ---"
    grep -aE "=== \[|Training motion|Training appearance|Edge-based init|Sanitized edge-init|visibility.npz|Traceback|RuntimeError|Out of memory|Killed|完成" "$LOG" 2>&1 | tail -30
    echo "--- 日志尾部 ---"
    tail -c 1500 "$LOG" 2>&1 | tr '\r' '\n' | tail -12
    exit 0
  fi
  echo "[$(date '+%H:%M:%S')] 作业 $JOB 状态=$STATE  日志 $(wc -c < "$LOG" 2>/dev/null || echo 0) 字节"
  sleep 60
done
