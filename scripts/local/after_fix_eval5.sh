#!/bin/bash
# Wait for the grey-initialisation run on the ORIGINAL upstream code, then
# compare it with the control that differs in exactly one thing: the initial
# colour of the EDGS seeds.
#
#   control  = upstream code, white background input, colour sampled from the
#              source pixel          -> output/lilang_870_880_white
#   treat    = upstream code, white background input, grey initialisation
#              -> output/lilang_870_880_white_grayonly
#
# The control's appearance stage only reached frame 7, so the rendered
# comparison covers frames 0..7.
#
# Usage: after_fix_eval5.sh JOB_ID [LIMIT_SECONDS]
set -uo pipefail

JOB="${1:?job id}"
LIMIT="${2:-3300}"
REPO="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"
PY="/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python"
OUT="$REPO/output/lilang_870_880_white_grayonly"
CTRL="$REPO/output/lilang_870_880_white"
CTRL_RENDER="$CTRL/render_control"
FIX4="$REPO/output/lilang_870_880_white_fix4"
BASE="$REPO/output/huangmeixi_870_999"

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
echo "############ 0) 种子的初始颜色：这是本轮唯一改变的东西 ############"
"$PY" scripts/local/seed_margin_compare.py \
  --seed "原码+源像素取色=${CTRL}/run/motion/track/edgs_init/point_cloud_0.ply" \
  --seed "原码+灰度初始=${OUT}/run/motion/track/edgs_init/point_cloud_0.ply" || true

echo
echo "############ 1) 帧0 几何统计 (单变量对照) ############"
"$PY" scripts/local/frame0_geometry_stats.py \
  --run "原码+源像素取色=${CTRL}/run" \
  --run "原码+灰度初始=${OUT}/run" \
  --source-path "$OUT/prepared/image_white" --camera-id 3

echo
echo "############ 2) 各通道钳位率 (单变量对照) ############"
"$PY" scripts/local/compare_green_collapse.py \
  --run "原码+源像素取色=${CTRL}/run" \
  --run "原码+灰度初始=${OUT}/run"

echo
echo "############ 3) 总表 (PSNR / IoU / 品红) ############"
"$PY" scripts/local/final_report.py \
  --run "870-999基线(原码,拉伸)=${BASE}/render_870_999=${BASE}/run_870_999" \
  --run "原码+源像素取色=${CTRL_RENDER}=${CTRL}/run" \
  --run "原码+灰度初始=${OUT}/render=${OUT}/run" \
  --run "第四轮全修复=${FIX4}/render=${FIX4}/run" \
  --noise "870-999基线=${BASE}/run_870_999" \
  --noise "白底原码=${CTRL}/run" \
  --frames 8 --cameras 4

echo
echo "############ 4) 逐帧表 ############"
"$PY" scripts/local/per_frame_table.py --render-dir "$OUT/render" --label "原码+灰度初始" --frames 10 --cameras 4
echo
"$PY" scripts/local/per_frame_table.py --render-dir "$CTRL_RENDER" --label "原码+源像素取色" --frames 8 --cameras 4

echo
echo "############ 5) 深品红 (G<40) ############"
"$PY" scripts/local/magenta_residual.py \
  --run "原码+源像素取色=${CTRL_RENDER}" \
  --run "原码+灰度初始=${OUT}/render" --frames 8 --cameras 4

echo
echo "############ 6) 品红像素由哪些高斯盖住 ############"
"$PY" scripts/local/magenta_probe.py --run "$OUT/run" --render-dir "$OUT/render" \
  --frame 7 --camera 0 --top 10 || true

echo
echo "############ 7) 预览与对照图 ############"
"$PY" scripts/local/make_preview.py \
  --render-dir "$OUT/render/render" \
  --out "$OUT/final_preview" \
  --sheet-pairs "0:0,3:0,5:0,9:0,0:1,0:2,0:3,5:3" \
  --video-frames 0 10 --video-camera 0 --fps 10 || true

"$PY" scripts/local/make_geo_compare_sheet.py \
  --control "${CTRL_RENDER}" \
  --treat "$OUT/render" \
  --control-label "原码+源像素取色" --treat-label "原码+灰度初始" \
  --pairs "0:3,0:0,3:3,5:3,7:0" --mode full \
  --out "$OUT/final_preview/sheet_full_ctrl_vs_gray.png" || true

"$PY" scripts/local/make_geo_compare_sheet.py \
  --control "${CTRL_RENDER}" \
  --treat "$OUT/render" \
  --control-label "原码+源像素取色" --treat-label "原码+灰度初始" \
  --pairs "0:3,0:0,3:3,5:3,7:0" --mode head \
  --out "$OUT/final_preview/sheet_head_ctrl_vs_gray.png" || true

echo
echo "### 完成 $(date)"
ls -la "$OUT/final_preview" 2>/dev/null || true
