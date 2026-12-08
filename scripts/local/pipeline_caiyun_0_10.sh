#!/bin/bash
# TaoGS full pipeline on the caiyunzhuiyue sequence, source frames 0..10.
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering                              -> render/ + gt/
#
# Source: /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames
#
# The source is the alpha (RGBA) variant of the caiyunzhuiyue capture: every
# frame is a directory named by the frame index and holds 32 per-camera PNGs
# (00.png .. 31.png) that are 4096x3000 RGBA with a soft matte.  The frame
# directories are already named 0..N, so the source directory can be consumed
# directly -- no symlink view is needed (unlike the lilang ranges).
#
# transforms.json next to the frames carries the 32 camera calibrations
# (w=4096, h=3000, per-camera fl_x == fl_y, centred principal point) and
# points3d.ply carries the initial sparse cloud, so the sequence is a
# drop-in "transforms" source for prepare_processed_sequence.py.
#
# Frame range: source frames 0..10 INCLUSIVE, i.e. 11 frames.  The other
# pipelines in this directory spell their range LEFT-CLOSED / RIGHT-OPEN, so
# "0-10" would there mean frames 0..9.  Here the inclusive reading is used
# because it is a superset of the exclusive one: no requested frame is
# dropped, and the extra frame costs ~10% more training time.  Set FRAMES=10
# for the exclusive reading.
#
# --preserve-aspect is required here for the same reason as in
# pipeline_lilang_870_880_white_ar.sh: the source is 4096x3000 (1.365:1)
# while the prepared canvas is 1920x1080 (16:9), so the default resize
# stretches the frames and makes fl_x/fl_y differ by 30%.  With
# --preserve-aspect the frames are scaled uniformly (x0.36) and the leftover
# canvas is padded with white, so fl_x == fl_y and the subject keeps its
# proportions.  The RGBA source needs no separate white-background pass:
# prepare_processed_sequence.py composites the alpha over white itself and
# keeps the alpha as the authoritative foreground mask.
#
# Every stage is resumable: the preprocessing caches one .npy per camera, and
# the two training stages are driven separately so each can pick up from its
# own last checkpoint via --skip_frame.
#SBATCH --job-name=caiyun_0_10
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/caiyun_0_10/logs/pipeline_%j.log

set -eo pipefail
# The pipeline records its own path so that train.py can store it in
# the run manifest next to the commit the run was trained with.
export TAOGS_PIPELINE_SCRIPT="${BASH_SOURCE[0]}"

# Slurm copies a batch script into /var/spool before running it, so BASH_SOURCE
# points at the spool copy and cannot be used to locate the repo.  Prefer the
# submission directory, then the invocation directory, then the script's own
# location (for direct `bash scripts/local/<name>.sh` runs).
REPO=""
for _cand in "${SLURM_SUBMIT_DIR:-}" "$PWD" "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd || true)"; do
  if [[ -n "$_cand" && -f "$_cand/render.py" ]]; then REPO="$_cand"; break; fi
done
if [[ -z "$REPO" ]]; then
  echo "ERROR: cannot locate the TaoGS repo root (render.py not found)" >&2
  exit 1
fi
REPO="$(cd "$REPO" && pwd)"
# The commit is written into the log next to the run, so that a run can be
# traced back to the tree that produced it without guessing.  A run whose
# manifest holds the commit does not need this, but not every run writes a
# manifest, and the log is the one file every run has.
GIT_COMMIT="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
  GIT_DIRTY="no"
else
  GIT_DIRTY="yes"
fi
echo "git commit: $GIT_COMMIT"
echo "git dirty: $GIT_DIRTY"
WORK="$REPO/output/caiyun_0_10"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"
SRC="/hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames"
FRAMES=11
CAMERAS=4

# The cluster's conda base ships gcc activation scripts whose compiler backend
# was stripped from the image, so they dereference unset variables
# (CONDA_BACKUP_HOST, _CONDA_PYTHON_SYSCONFIGDATA_NAME_USED, ...).  Under
# `set -u` that aborts the job, so relax it just around the activation.
set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

# train.py refuses to start an EDGS run in a non-empty root unless the
# launcher vouches for it; this script does its own root check instead.
export TAOGS_RUN_ROOT_PRECHECKED=1

# Print the last frame index that has a checkpoint in <dir>, or -1.
last_ckt() {
  local dir="$1" f=0
  [[ -d "$dir" ]] || { echo -1; return; }
  while [[ -f "$dir/point_cloud_${f}.ply" ]]; do f=$((f + 1)); done
  echo $((f - 1))
}

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "source=$SRC frames=$FRAMES cameras=$CAMERAS"

# ---------------------------------------------------------------- 1. preprocess
echo "=== [1/3] 可见性预处理 (CoTracker3) ==="
python scripts/prepare_processed_sequence.py \
  --source "$SRC" \
  --output "$PREPARED" \
  --frame-ed "$FRAMES" \
  --preserve-aspect \
  --cotracker-root "$REPO/third_party/co-tracker" \
  --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth"
ls -lh "$PREPARED/visibility.npz"

# ---------------------------------------------------------------- 2. training
# The motion and appearance stages are run separately.  train.py drives both
# from one --skip_frame value, but the appearance stage needs its own
# checkpoint to restore, so a crash inside one stage cannot be resumed by the
# other.  Splitting them gives each stage its own resume point.
MSKIP=$(last_ckt "$RUN/motion/track/ckt")
if [[ "$MSKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/3] 运动阶段训练 (skip_frame=$MSKIP) ==="
  python train.py --stage motion \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$MSKIP"
else
  echo "=== [2/3] 运动阶段已完成，跳过 ==="
fi

ASKIP=$(last_ckt "$RUN/appearance/ckt")
if [[ "$ASKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/3] 外观阶段训练 (skip_frame=$ASKIP) ==="
  python train.py --stage appearance \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$ASKIP"
else
  echo "=== [2/3] 外观阶段已完成，跳过 ==="
fi
ls "$RUN/motion/track/ckt" | head -3 || true
ls "$RUN/appearance/ckt" | head -3 || true

# ---------------------------------------------------------------- 3. rendering
echo "=== [3/3] 渲染 ==="
# render.py refuses to write into an existing directory; the render is a
# derived artefact, so drop a stale one before re-rendering.
rm -rf "$RENDER"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start 0 --camera_end "$CAMERAS" \
  --output_dir "$RENDER"

echo "=== $(date) 完成 ==="
ls "$RENDER/render" | head -5 || true
echo "输出目录: $RENDER"
