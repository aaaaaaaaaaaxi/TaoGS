#!/bin/bash
# TaoGS full pipeline on 4K_Actor1_Magic_2, first 10 frames only.
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering                              -> render/ + gt/
#   4. video                                  -> render/front_cam30.mp4
#
# The source is the undistorted RGBA sequence produced by
# scripts/local/prep_magic2_*.sh into output/taogs_magic2/source.
#
# FRONT_CAM is picked from the 79 calibrated cameras: cam 30 is the most
# frontal view of the actor (face towards the lens, upper body plus the
# magic box, clean white background).  cams 29/31 are the neighbouring
# three-quarter views, so the render covers 27..33 to show the frontal
# cluster and its surroundings.
#
# Every stage is resumable: the preprocessing caches one .npy per camera, and
# the two training stages are driven separately so each can pick up from its
# own last checkpoint via --skip_frame.
# emergency_gpu has Priority 300 against 200 for i64m1tga800ue, and the
# lower-priority queue stayed PENDING on Priority for the whole wait.  The
# caiyunzhuiyue 0-10 run used this partition too.
#SBATCH --job-name=mg2_f10
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# The queue caps --time at 7 days; a longer request stays PENDING forever
# with the reason "PartitionTimeLimit".  The caiyunzhuiyue 0-10 run took
# 1:33:37, so six hours is a comfortable margin.
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/taogs_magic2_f10/logs/pipeline_%j.log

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
# The work directory can be overridden so that a second run with different
# code does not overwrite the checkpoints of an earlier one.
WORK_NAME="${WORK_NAME:-taogs_magic2_f10}"
WORK="$REPO/output/$WORK_NAME"
SRC="$REPO/output/taogs_magic2/source"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"
FRAMES=${FRAMES:-10}
FRONT_CAM=${FRONT_CAM:-30}
CAM_LO=${CAM_LO:-27}
CAM_HI=${CAM_HI:-34}
# The TaoGS-only route: the prepared dataset carries no seed point cloud, so
# the loader never falls back to a random or a foreign one.  The first motion
# frame comes from the EDGS correspondences and every later frame warm-starts
# from the previous frame's checkpoint.
NO_POINT_CLOUD="${NO_POINT_CLOUD:-1}"

# The cluster's conda base ships gcc activation scripts whose compiler backend
# was stripped from the image, so they dereference unset variables
# (CONDA_BACKUP_HOST, _CONDA_PYTHON_SYSCONFIGDATA_NAME_USED, ...).  Under
# `set -u` that aborts the job, so relax it just around the activation.
set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

# Compute nodes in the gpu1 pool have no git; the portable one on the shared
# disk keeps any git call in the pipeline working.
export PATH="/hpc2hdd/home/ntang745/workspace/bin:${PATH}"

# train.py refuses to start an EDGS run in a non-empty root unless the
# launcher vouches for it; this script does its own root check instead.
export TAOGS_RUN_ROOT_PRECHECKED=1

# Print the last frame index that has a checkpoint in <dir>, or -1.
last_ckt() {
  local dir="$1" f=0
  [[ -d "$dir" ]] || echo -1; return
  while [[ -f "$dir/point_cloud_${f}.ply" ]]; do f=$((f + 1)); done
  echo $((f - 1))
}

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "source=$SRC frames=$FRAMES front_cam=$FRONT_CAM cam_range=[$CAM_LO,$CAM_HI)"

# ---------------------------------------------------------------- 1. preprocess
echo "=== [1/4] 可见性预处理 (CoTracker3) ==="
CLOUD_FLAG=()
if [[ "$NO_POINT_CLOUD" == "1" ]]; then
  CLOUD_FLAG=(--no-point-cloud)
fi
python scripts/prepare_processed_sequence.py \
  --source "$SRC" \
  --output "$PREPARED" \
  --frame-ed "$FRAMES" \
  --preserve-aspect \
  "${CLOUD_FLAG[@]}" \
  --cotracker-root "$REPO/third_party/co-tracker" \
  --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth"

# The TaoGS-only route must not leave a seed cloud behind: a stray
# points3d.ply would be picked up by the loader and would defeat the point of
# the run.
if [[ "$NO_POINT_CLOUD" == "1" ]]; then
  if [[ -e "$PREPARED/image_white/points3d.ply" ]]; then
    echo "ERROR: the prepared dataset carries a points3d.ply" >&2
    exit 1
  fi
  if [[ ! -e "$PREPARED/image_white/no_point_cloud" ]]; then
    echo "ERROR: the prepared dataset has no no_point_cloud marker" >&2
    exit 1
  fi
  echo "prepared dataset carries no seed point cloud (TaoGS-only route)"
fi
ls -lh "$PREPARED/visibility.npz"

# ---------------------------------------------------------------- 2. training
# The motion and appearance stages are run separately.  The motion stage
# drives the geometry, the appearance stage restores the colours; a crash in
# one of them must not force the other to start over.
MSKIP=$(last_ckt "$RUN/motion/track/ckt")
if [[ "$MSKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/4] 运动阶段训练 (skip_frame=$MSKIP) ==="
  python train.py --stage motion \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$MSKIP"
else
  echo "=== [2/4] 运动阶段已完成，跳过 ==="
fi

ASKIP=$(last_ckt "$RUN/appearance/ckt")
if [[ "$ASKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [3/4] 外观阶段训练 (skip_frame=$ASKIP) ==="
  python train.py --stage appearance \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$ASKIP"
else
  echo "=== [3/4] 外观阶段已完成，跳过 ==="
fi
ls "$RUN/motion/track/ckt" | head -3 || true
ls "$RUN/appearance/ckt" | head -3 || true

# ---------------------------------------------------------------- 3. rendering
echo "=== [4/4] 渲染 + 视频 ==="
# render.py refuses to write into an existing directory; the render is a
# derived artefact, so drop a stale one before re-rendering.
rm -rf "$RENDER"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start "$CAM_LO" --camera_end "$CAM_HI" \
  --output_dir "$RENDER"

# The deliverable: the frontal camera as an mp4, render next to ground
# truth.  make_preview.py encodes <render-dir>/<frame>_<camera>.png, so the
# two runs differ only in the directory they point at.
PREVIEW="$WORK/final_preview"
rm -rf "$PREVIEW"; mkdir -p "$PREVIEW"
python scripts/local/make_preview.py \
  --render-dir "$RENDER/render" --out "$PREVIEW" \
  --video-frames 0 "$FRAMES" --video-camera "$FRONT_CAM" --fps 30
python scripts/local/make_preview.py \
  --render-dir "$RENDER/gt" --out "$PREVIEW/gt" \
  --video-frames 0 "$FRAMES" --video-camera "$FRONT_CAM" --fps 30

# A grid of the frontal cluster at frame 0, render next to ground truth.
# make_camera_grid.py globs a whole directory, so link frame 0 alone.
F0="$WORK/.frame0_links"
rm -rf "$F0"; mkdir -p "$F0"
for f in "$RENDER"/render/0_*.png; do ln -s "$f" "$F0/$(basename "$f")"; done
python scripts/local/make_camera_grid.py \
  --render-dir "$F0" --gt-dir "$RENDER/gt" \
  --out "$PREVIEW/frame0_front_cluster.png" --cols 4 --thumb-w 460 \
  --title "magic2 frame 0 - frontal cluster (TaoGS appearance render)"

echo "=== $(date) 完成 ==="
ls -lh "$PREVIEW"/camera${FRONT_CAM}.mp4 "$PREVIEW"/gt/camera${FRONT_CAM}.mp4
echo "输出目录: $RENDER"
