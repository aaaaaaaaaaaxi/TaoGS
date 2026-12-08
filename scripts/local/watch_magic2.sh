#!/bin/bash
# Milestone watcher for the TaoGS pipeline job on 4K_Actor1_Magic_2.
#
# Usage: watch_magic2.sh [milestone]
#   preprocess   visibility.npz appeared
#   motion       the motion stage produced its first checkpoint
#   motion_half  the motion stage passed the halfway mark
#   topology    the log recorded an EDGS "added new points" event
#   appearance   the appearance stage produced its first checkpoint
#   done         the job left the queue
#
# A state file records which milestones were already reported, so a milestone
# only wakes the session once.  Without an argument the watcher reports the
# current state and exits.
JOB=13412448
LOGDIR="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$REPO/output/taogs_magic2"
STATE="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/.mg2_watch_state"
LIMIT=$((55 * 60))
START=$(date +%s)

mkdir -p "$(dirname "$STATE")"
touch "$STATE"

count() { ls "$1" 2>/dev/null | wc -l; }
state_of() {
  sacct -j "$JOB" --format=State -n -P 2>/dev/null | grep -vE "\.extern|\.batch" | head -1 || true
}
reached() {
  grep -qxF "$1" "$STATE" && return 0
  return 1
}
mark() { echo "$1" >> "$STATE"; }

progress() {
  echo "  预处理机位: $(count "$WORK/prepared/camera_visibility")/79" \
       "  运动检查点: $(count "$WORK/run/motion/track/ckt")" \
       "  外观检查点: $(count "$WORK/run/appearance/ckt")"
}

check_milestone() {
  local m="$1"
  case "$m" in
    preprocess)
      [[ -f "$WORK/prepared/visibility.npz" ]] && return 0 ;;
    motion)
      [[ "$(count "$WORK/run/motion/track/ckt")" -ge 1 ]] && return 0 ;;
    motion_half)
      [[ "$(count "$WORK/run/motion/track/ckt")" -ge 117 ]] && return 0 ;;
    topology)
      grep -aq "EDGS added new points" "$LOGDIR/mg2_pipe_${JOB}.log" && return 0 ;;
    appearance)
      [[ "$(count "$WORK/run/appearance/ckt")" -ge 1 ]] && return 0 ;;
    done)
      local s; s=$(state_of "$JOB")
      [[ -n "$s" && "$s" != "PENDING" && "$s" != "RUNNING" ]] && return 0 ;;
  esac
  return 1
}

TARGET="${1:-}"
if [[ -n "$TARGET" ]]; then
  while true; do
    NOW=$(date +%s)
    if [[ $((NOW - START)) -ge "$LIMIT" ]]; then
      echo "=== 看门狗时间片结束 $(date) ==="
      progress
      break
    fi
    if ! reached "$TARGET" && check_milestone "$TARGET"; then
      mark "$TARGET"
      echo "=== 里程碑 [$TARGET] 达成 $(date) ==="
      progress
      grep -a "EDGS\|Saved\|Training complete\|opacity cap\|Rendering complete" \
           "$LOGDIR/mg2_pipe_${JOB}.log" 2>&1 | tail -8
      break
    fi
    # A failure must always surface, even if the milestone was already seen.
    S=$(state_of "$JOB")
    if [[ -n "$S" && "$S" != "PENDING" && "$S" != "RUNNING" ]]; then
      echo "=== 作业 $JOB 终止: $S $(date) ==="
      grep -a "EDGS\|Saved\|Training complete\|Error\|Traceback\|Rendering complete" \
           "$LOGDIR/mg2_pipe_${JOB}.log" 2>&1 | tail -20
      break
    fi
    sleep 60
  done
fi

echo "=== 作业状态 $(date) ==="
squeue -j "$JOB" -o "%.18i %.16j %.8T %.10M %R" 2>&1
