#!/bin/bash
# Smoke test for the render -> preview -> grid chain of pipeline_magic2_f10.sh.
#
# The full run waits for an A800 in the emergency_gpu queue, so this validates
# the part that was rewritten (make_preview.py for the mp4, make_camera_grid.py
# for the frame-0 grid) against the checkpoints that already exist in
# output/taogs_magic2/run/motion/track/ckt.  The motion stage is enough here:
# render.py loads whatever stage is asked for, and the video and grid code does
# not care which stage produced the images.
#
# It writes into its own output directory and touches nothing the real run
# uses.
#SBATCH --job-name=mg2_f10_smoke
#SBATCH --partition=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:25:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/taogs_magic2_f10/logs/smoke_%j.log

set -eo pipefail

REPO=""
for _cand in "${SLURM_SUBMIT_DIR:-}" "$PWD" "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd || true)"; do
  if [[ -n "$_cand" && -f "$_cand/render.py" ]]; then REPO="$_cand"; break; fi
done
if [[ -z "$REPO" ]]; then
  echo "ERROR: cannot locate the TaoGS repo root (render.py not found)" >&2
  exit 1
fi
REPO="$(cd "$REPO" && pwd)"

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

WORK="$REPO/output/taogs_magic2_f10/smoke"
RUN="$REPO/output/taogs_magic2/run"
OUT="$WORK/render"
PREVIEW="$WORK/final_preview"
FRONT_CAM=30
CAM_LO=27
CAM_HI=34

rm -rf "$WORK"
mkdir -p "$WORK" "$PREVIEW"
echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== 1/4 render frame 0, cameras $CAM_LO..$((CAM_HI-1)) (motion stage) ==="
python render.py -m "$RUN" --stage motion \
  --frame_st 0 --frame_ed 1 \
  --camera_start "$CAM_LO" --camera_end "$CAM_HI" \
  --output_dir "$OUT"

echo "=== 2/4 mp4 via make_preview.py ==="
python scripts/local/make_preview.py \
  --render-dir "$OUT/render" --out "$PREVIEW" \
  --video-frames 0 1 --video-camera "$FRONT_CAM" --fps 30

echo "=== 3/4 grid via make_camera_grid.py ==="
F0="$WORK/.frame0_links"
mkdir -p "$F0"
for f in "$OUT"/render/0_*.png; do ln -s "$f" "$F0/$(basename "$f")"; done
python scripts/local/make_camera_grid.py \
  --render-dir "$F0" --gt-dir "$OUT/gt" \
  --out "$PREVIEW/frame0_front_cluster.png" --cols 4 --thumb-w 460 \
  --title "magic2 frame 0 - frontal cluster (smoke test, motion stage)"

echo "=== 4/4 artefacts ==="
ls -lh "$PREVIEW"/*.mp4 "$PREVIEW"/*.png
echo "render files: $(ls "$OUT/render" | wc -l)  gt files: $(ls "$OUT/gt" | wc -l)"
echo "=== $(date) smoke OK ==="
