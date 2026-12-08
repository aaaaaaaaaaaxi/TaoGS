#!/bin/bash
# Wait for the lilang 870-880 "white + preserve-aspect + native visibility" run
# to leave the queue, then produce the comparison tables and preview images.
#
# Usage: after_arn_eval.sh JOB_ID [LIMIT_SECONDS]
set -uo pipefail

JOB="${1:?job id}"
LIMIT="${2:-3000}"
REPO="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"
PY="/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python"
OUT="$REPO/output/lilang_870_880_white_arn"
BASE="$REPO/output/huangmeixi_870_999"
WHITE="$REPO/output/lilang_870_880_white"
AR="$REPO/output/lilang_870_880_white_ar"

cd "$REPO"

echo "### 等待作业 $JOB 结束（上限 ${LIMIT}s）..."
START=$(date +%s)
while true; do
  NOW=$(date +%s)
  if [[ $((NOW - START)) -ge "$LIMIT" ]]; then
    echo "### 等待窗口结束，作业仍在运行"
    squeue -j "$JOB" -o "%.10i %.8T %.10M %R"
    exit 1
  fi
  STATE=$(squeue -j "$JOB" -h -o "%T" 2>/dev/null | head -1)
  if [[ -z "$STATE" ]]; then
    echo "### 作业 $JOB 已离开队列 $(date)"
    sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode -n 2>&1 | head -5
    break
  fi
  echo "[$(date '+%H:%M:%S')] 状态=$STATE  appearance ckpt=$(ls "$OUT/run/appearance/ckt" 2>/dev/null | wc -l)  render=$(ls "$OUT/render/render" 2>/dev/null | wc -l)"
  sleep 45
done

echo
echo "### 渲染产物计数"
ls "$OUT/render/render" 2>/dev/null | wc -l
ls "$OUT/render/gt" 2>/dev/null | wc -l

echo
echo "############ 1) 各通道钳位率对比 ############"
"$PY" scripts/local/compare_green_collapse.py \
  --run "870-999基线(拉伸)=${BASE}/run_870_999" \
  --run "白底拉伸=${WHITE}/run" \
  --run "白底等比=${AR}/run" \
  --run "白底等比+native=${OUT}/run"

echo
echo "############ 2) 总表 (PSNR / IoU / 品红) ############"
"$PY" scripts/local/final_report.py \
  --run "870-999基线(拉伸)=${BASE}/render_870_999=${BASE}/run_870_999" \
  --run "白底拉伸=${WHITE}/render=${WHITE}/run" \
  --run "白底等比=${AR}/render=${AR}/run" \
  --run "白底等比+native=${OUT}/render=${OUT}/run" \
  --noise "白底拉伸=${WHITE}/run" \
  --noise "870-999基线=${BASE}/run_870_999" \
  --frames 10 --cameras 4

echo
echo "############ 3) 逐帧 PSNR ############"
"$PY" scripts/local/compare_runs.py \
  --run "870-999基线(拉伸)=${BASE}/render_870_999=${BASE}/run_870_999" \
  --run "白底等比+native=${OUT}/render=${OUT}/run" \
  --frames 10 --cameras 4

echo
echo "############ 4) 预览图 ############"
"$PY" scripts/local/make_preview.py \
  --render-dir "$OUT/render" \
  --out "$OUT/final_preview" \
  --sheet-pairs "0:0,3:0,5:0,9:0,0:1,0:2,0:3,5:3" \
  --video-frames 0 10 --video-camera 0 --fps 10 || true

"$PY" scripts/local/make_ab_sheet.py \
  --control "${BASE}/render_870_999" \
  --treat "$OUT/render" \
  --pairs "0:0,0:3,3:0,5:3,9:0,9:3" \
  --out "$OUT/final_preview/sheet_baseline_vs_arn.png" || true

echo
echo "### 完成 $(date)"
ls -la "$OUT/final_preview" 2>/dev/null || true
