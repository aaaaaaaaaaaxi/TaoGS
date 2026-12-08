#!/bin/bash
# Watch the lilang 110-120 TaoGS pipeline job until it leaves the queue.
#
#   scripts/local/watch_lilang_110_120.sh [job_id] [max_minutes]
#
# Reports once when the job starts running (with the node and the first log
# lines) and once more when it leaves the queue.  Exits non-zero if the job
# ends in a non-COMPLETED state so the caller notices the failure.
set -uo pipefail

JOB=${1:-13416805}
MAX_MIN=${2:-300}
WORK=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_110_120
LOG="$WORK/logs/pipeline_${JOB}.log"

deadline=$(( $(date +%s) + MAX_MIN * 60 ))
started=0

while :; do
  state=$(squeue -h -j "$JOB" -o "%t" 2>/dev/null | head -1)
  if [[ -z "$state" ]]; then
    # Not in the queue any more: completed, failed, or cancelled.
    final=$(sacct -j "$JOB" -n -X -o State 2>/dev/null | head -1 | awk '{print $1}')
    echo "[$(date '+%F %T')] job=$JOB 已离开队列, sacct State=${final:-未知}"
    if [[ -f "$LOG" ]]; then
      echo "--- 日志尾部 ---"
      tail -30 "$LOG"
    fi
    [[ "$final" == COMPLETED ]] && exit 0
    exit 1
  fi

  if [[ "$started" == 0 && "$state" == R ]]; then
    started=1
    node=$(squeue -h -j "$JOB" -o "%N" 2>/dev/null | head -1)
    echo "[$(date '+%F %T')] job=$JOB 已启动, 节点=$node"
    sleep 45
    if [[ -f "$LOG" ]]; then
      echo "--- 启动日志 ---"
      head -25 "$LOG"
    fi
  fi

  [[ $(date +%s) -gt $deadline ]] && { echo "[$(date '+%F %T')] 等待超时 ${MAX_MIN} 分钟, job=$JOB 仍在 $state"; exit 2; }
  sleep 60
done
