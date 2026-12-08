#!/bin/bash
# Long-lived supervisor for the TaoGS pipeline job on 4K_Actor1_Magic_2.
#
# It waits for the first of a set of events, prints a diagnosis, and exits so
# the owning session can act.  Unlike watch_magic2.sh, which fires once per
# milestone, this script can hold a single event for many hours so it does
# not need to be re-armed every hour.
#
# Usage: supervise_magic2.sh [event ...]
#   motion_half   the motion stage passed the halfway mark
#   appearance    the appearance stage produced its first checkpoint
#   exit          the job left the queue (completed or failed)
#
# Environment:
#   LIMIT   max seconds to wait before giving up with a heartbeat (default 43200)
#
# Exit codes: 0 = the watched event happened, 1 = the wait window expired.
set -uo pipefail

JOB=13412448
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$REPO/output/taogs_magic2"
LOGDIR="$REPO/output/logs"
LOG="$LOGDIR/mg2_pipe_${JOB}.log"
LIMIT=${LIMIT:-43200}
START=$(date +%s)

EVENTS=("$@")
if [[ ${#EVENTS[@]} -eq 0 ]]; then
  EVENTS=(motion_half appearance exit)
fi

count() { ls "$1" 2>/dev/null | wc -l; }

# The last frame index that has a checkpoint, mirroring last_ckt() in
# pipeline_magic2.sh, so a crashed job can be resumed from the right frame.
last_ckt() {
  local dir="$1" f=0
  [[ -d "$dir" ]] || { echo -1; return; }
  while [[ -f "$dir/point_cloud_${f}.ply" ]]; do f=$((f + 1)); done
  echo $((f - 1))
}

state_of() {
  sacct -j "$JOB" --format=State -n -P 2>/dev/null \
    | grep -vE "\.extern|\.batch|\.0" | head -1 || true
}

progress() {
  local m a
  m=$(count "$WORK/run/motion/track/ckt")
  a=$(count "$WORK/run/appearance/ckt")
  echo "  运动检查点: $m / 234 (最后一帧 $(last_ckt "$WORK/run/motion/track/ckt"))"
  echo "  外观检查点: $a / 234 (最后一帧 $(last_ckt "$WORK/run/appearance/ckt"))"
  echo "  作业状态:   $(state_of "$JOB")"
}

has_event() {
  local e="$1"
  case "$e" in
    motion_half)
      [[ "$(count "$WORK/run/motion/track/ckt")" -ge 117 ]] && return 0 ;;
    appearance)
      [[ "$(count "$WORK/run/appearance/ckt")" -ge 1 ]] && return 0 ;;
    exit)
      local s; s=$(state_of "$JOB")
      [[ -n "$s" && "$s" != "PENDING" && "$s" != "RUNNING" ]] && return 0 ;;
  esac
  return 1
}

report_exit() {
  local s; s=$(state_of "$JOB")
  echo "=== 作业 $JOB 离开队列: ${s:-未知} $(date) ==="
  progress
  echo "--- 日志尾部 ---"
  grep -aE "EDGS|Saved|Training complete|opacity cap|Rendering complete|Error|Traceback|RuntimeError|Out of memory|Killed" \
    "$LOG" 2>&1 | tail -25
  echo "--- 日志原始尾部 ---"
  tail -c 3000 "$LOG" 2>&1 | tr '\r' '\n' | tail -20
}

while true; do
  NOW=$(date +%s)
  if [[ $((NOW - START)) -ge "$LIMIT" ]]; then
    echo "=== 等待窗口结束，未触发事件 $(date) ==="
    progress
    exit 1
  fi

  for e in "${EVENTS[@]}"; do
    if has_event "$e"; then
      echo "=== 事件 [$e] 触发 $(date) ==="
      if [[ "$e" == "exit" ]]; then
        report_exit
      else
        progress
      fi
      exit 0
    fi
  done

  sleep 60
done
