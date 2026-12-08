#!/bin/bash
# Wait for the caiyunzhuiyue pipeline job to leave the Slurm queue, then print
# a compact verification summary of every stage.
#
# Usage: wait_and_verify.sh JOB_ID WORK_DIR LOG_PATH
set -uo pipefail

JOB="${1:?job id}"
WORK="${2:?work dir}"
LOG="${3:?log path}"
REPO="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"

while true; do
  STATE=$(squeue -j "$JOB" -h -o "%T" 2>/dev/null | head -1)
  if [[ -z "$STATE" ]]; then
    break
  fi
  echo "[$(date '+%H:%M:%S')] job=$JOB state=$STATE log=$(wc -c < "$LOG" 2>/dev/null || echo 0)B"
  sleep 120
done

echo "=== job left the queue at $(date) ==="
sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode -n 2>&1 | head -5

echo "=== stage markers ==="
grep -aE "=== \[|Inputs complete|Training complete|Traceback|RuntimeError|Out of memory|Killed" "$LOG" 2>&1 | tail -20

echo "=== artefacts ==="
for p in "$WORK/prepared/visibility.npz" \
         "$WORK/prepared/image_white/transforms.json" \
         "$WORK/run/motion/track/ckt" \
         "$WORK/run/appearance/ckt" \
         "$WORK/render/render" \
         "$WORK/render/gt" \
         "$WORK/render/manifest.json"; do
  if [[ -e "$p" ]]; then
    if [[ -d "$p" ]]; then
      echo "OK   dir  $p  ($(ls -1 "$p" | wc -l) entries)"
    else
      echo "OK   file $p  ($(stat -c%s "$p") bytes)"
    fi
  else
    echo "MISS      $p"
  fi
done

echo "=== motion ckt list ==="
ls "$WORK/run/motion/track/ckt" 2>/dev/null | sort -t_ -k3 -n | tr '\n' ' '; echo
echo "=== appearance ckt list ==="
ls "$WORK/run/appearance/ckt" 2>/dev/null | sort -t_ -k3 -n | tr '\n' ' '; echo
echo "=== render files ==="
ls "$WORK/render/render" 2>/dev/null | tr '\n' ' '; echo
echo "=== log tail ==="
tail -c 1200 "$LOG" 2>&1 | tr '\r' '\n' | tail -12
