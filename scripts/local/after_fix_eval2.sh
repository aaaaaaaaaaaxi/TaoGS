#!/bin/bash
# Wait for the second fix round to leave the queue, then compare it with the
# 870-999 baseline and with the first fix round.
#
# Usage: after_fix_eval2.sh JOB_ID [LIMIT_SECONDS]
set -uo pipefail

JOB="${1:?job id}"
LIMIT="${2:-3300}"
REPO="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"
PY="/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python"
OUT="$REPO/output/lilang_870_880_white_fix2"
FIX1="$REPO/output/lilang_870_880_white_fix"
BASE="$REPO/output/huangmeixi_870_999"
WHITE="$REPO/output/lilang_870_880_white"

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
  echo "[$(date '+%H:%M:%S')] 状态=$STATE  motion ckpt=$(ls "$OUT/run/motion/track/ckt" 2>/dev/null | wc -l)  appearance ckpt=$(ls "$OUT/run/appearance/ckt" 2>/dev/null | wc -l)  render=$(ls "$OUT/render/render" 2>/dev/null | wc -l)"
  sleep 45
done

echo
echo "############ 1) 帧0 几何统计 (cam3 特写) ############"
# 这一轮第一次带着修好的锚点跑，几何结论首次可信
"$PY" scripts/local/frame0_geometry_stats.py \
  --run "870-999基线(拉伸)=${BASE}/run_870_999" \
  --run "第一轮修复=${FIX1}/run" \
  --run "第二轮修复=${OUT}/run" \
  --source-path "$OUT/prepared/image_white" --camera-id 3

echo
echo "############ 2) 各通道钳位率 ############"
"$PY" scripts/local/compare_green_collapse.py \
  --run "870-999基线(拉伸)=${BASE}/run_870_999" \
  --run "第一轮修复=${FIX1}/run" \
  --run "第二轮修复=${OUT}/run"

echo
echo "############ 3) 总表 (PSNR / IoU / 品红) ############"
"$PY" scripts/local/final_report.py \
  --run "870-999基线(拉伸)=${BASE}/render_870_999=${BASE}/run_870_999" \
  --run "第一轮修复=${FIX1}/render=${FIX1}/run" \
  --run "第二轮修复=${OUT}/render=${OUT}/run" \
  --noise "870-999基线=${BASE}/run_870_999" \
  --noise "白底拉伸=${WHITE}/run" \
  --frames 10 --cameras 4

echo
echo "############ 4) 逐帧表 ############"
# 关键问题：品红是否还随帧号单调恶化
"$PY" scripts/local/per_frame_table.py --render-dir "$OUT/render" --label "第二轮修复" --frames 10 --cameras 4
echo
"$PY" scripts/local/per_frame_table.py --render-dir "$FIX1/render" --label "第一轮修复" --frames 10 --cameras 4

echo
echo "############ 5) PSNR 分解 (白边 vs 人物本体) ############"
"$PY" scripts/local/psnr_decompose.py \
  --run "870-999基线(拉伸)=${BASE}/render_870_999" \
  --run "第一轮修复=${FIX1}/render" \
  --run "第二轮修复=${OUT}/render" \
  --pad-left 222 --pad-right 1697 --frames 10 --cameras 4

echo
echo "############ 6) 预览与对照图 ############"
"$PY" scripts/local/make_preview.py \
  --render-dir "$OUT/render/render" \
  --out "$OUT/final_preview" \
  --sheet-pairs "0:0,3:0,5:0,9:0,0:1,0:2,0:3,5:3" \
  --video-frames 0 10 --video-camera 0 --fps 10 || true

"$PY" scripts/local/make_geo_compare_sheet.py \
  --control "${FIX1}/render" \
  --treat "$OUT/render" \
  --control-label "第一轮修复" --treat-label "第二轮修复" \
  --pairs "0:3,0:0,3:3,5:3,9:0" --mode head \
  --out "$OUT/final_preview/sheet_head_fix1_vs_fix2.png" || true

"$PY" scripts/local/make_geo_compare_sheet.py \
  --control "${FIX1}/render" \
  --treat "$OUT/render" \
  --control-label "第一轮修复" --treat-label "第二轮修复" \
  --pairs "0:3,0:0,3:3,5:3,9:0" --mode full \
  --out "$OUT/final_preview/sheet_full_fix1_vs_fix2.png" || true

"$PY" scripts/local/make_geo_compare_sheet.py \
  --control "${BASE}/render_870_999" \
  --treat "$OUT/render" \
  --control-label "870-999基线" --treat-label "第二轮修复" \
  --pairs "0:3,0:0,3:3,5:3,9:0" --mode full \
  --out "$OUT/final_preview/sheet_full_baseline_vs_fix2.png" || true

echo
echo "### 完成 $(date)"
ls -la "$OUT/final_preview" 2>/dev/null || true
