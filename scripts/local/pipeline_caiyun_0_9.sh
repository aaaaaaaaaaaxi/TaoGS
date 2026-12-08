#!/bin/bash
# TaoGS full pipeline on caiyunzhuiyue, source frames 0..9 (the first ten frames).
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering (all 32 cameras)             -> render/ + gt/
#   4. preview                                -> front_cam*.mp4 + camera grid
#
# SOURCE
# ------
# /hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames
# holds 2996 frame directories (0..2995), each with 32 RGBA camera images at
# 4096x3000, plus transforms.json (the 32 camera calibrations) and points3d.ply.
#
# The frame directories are already named 0..N, so the loader addresses the ten
# frames we want directly: unlike the lilang ranges there is NO symlink view
# to build here.  The frame range is the first ten frames, i.e. 0..9.
#
# WHY THERE IS NO points3d.ply IN THE PREPARED DATA
# --------------------------------------------------
# TaoGS initialises the first motion frame from EDGS correspondences (RoMa
# triangulated between the camera views) and every later frame from the
# previous frame's own checkpoint (run/.../cpc/*.ply).  The points3d.ply that
# sits next to the source frames is not part of that chain, so the
# preprocessing is called with --no-point-cloud: the prepared dataset carries
# the "no_point_cloud" marker and the loader fails loudly instead of silently
# seeding the run from a foreign cloud.
#
# PREPROCESSING FLAGS
# -------------------
#   --preserve-aspect          the source is 4096x3000 (4:3) and the prepared
#                              canvas is 1920x1080 (16:9).  The default resize
#                              would stretch the frames and make fl_x differ
#                              from fl_y by 30%.  With --preserve-aspect the
#                              frames are scaled uniformly and the leftover
#                              canvas is padded white.
#   --visibility-resolution native
#                              CoTracker sees the untouched 4096x3000 source,
#                              so the foreground mask keeps its full detail and
#                              the query points land on real pixels.
#
# THE FRONT CAMERAS
# -----------------
# The 32 cameras sit in a ring around the performer.  A face detector run over
# the ground-truth frame 0 finds the face in cameras 07, 08, 09, 10, 11, 12,
# 15 and 24; the head crops show 07/09/10/12 at three-quarter angles, 24 to
# be the BACK of the head (a false positive), 08 a full body at a slight angle,
# and 11 the face square on to the lens.  The rig mixes two focal lengths:
# 07/11/15 are telephoto portraits (f_x ~ 10200, 22 deg FOV) and 04/08/12 are
# normal lens full-body shots (f_x ~ 4750, 47 deg FOV).
#
# So the two front views are:
#   11  the close-up of the face, straight on
#   08  the full body, facing the lens
# Both are rendered to video, together with their ground-truth counterparts.
#
# Every stage is resumable: the preprocessing caches one .npy per camera, and
# the two training stages are driven separately so each can pick up from its
# own last checkpoint via --skip_frame.
#SBATCH --job-name=caiyun_f0_9
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/caiyun_0_9/logs/pipeline_%j.log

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
WORK_NAME="${WORK_NAME:-caiyun_0_9}"
WORK="$REPO/output/$WORK_NAME"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"
SOURCE="/hpc2hdd/home/ntang745/workspace/HiFiHuman/caiyunzhuiyue/toning_alpha/color_frames"
FRAME_ST=0
FRAME_ED=10
FRAMES=$((FRAME_ED - FRAME_ST))
CAMERAS=32
# The prepared canvas.  1920x1080 is the TaoGS default; 2048x1500 is exactly
# half of the 4096x3000 source, so --preserve-aspect needs no padding at all
# and the 4:3 geometry survives end to end.
CANVAS_W="${CANVAS_W:-1920}"
CANVAS_H="${CANVAS_H:-1080}"
# The two frontal cameras of the rig: 11 is the close-up of the face, 08 the
# full body.  Both are used for the preview videos.
FRONT_CAMS=(11 08)
# Frame rate of the watchable preview video.  Ten frames at 29.97 fps is a
# third of a second, which reads as a flash rather than a video, so the main
# video is written at 6 fps (1.7 s) and a timing-accurate 29.97 fps copy is
# written next to it.
VIDEO_FPS="${VIDEO_FPS:-6}"

mkdir -p "$WORK/logs"

# One pipeline at a time: a second job on the same work directory would
# overwrite the checkpoints of the first one.
exec 9>"$WORK/.pipeline.lock"
if ! flock -n 9; then
  echo "ERROR: another caiyun pipeline is already running ($WORK)" >&2
  exit 1
fi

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
  [[ -d "$dir" ]] || { echo -1; return; }
  while [[ -f "$dir/point_cloud_${f}.ply" ]]; do f=$((f + 1)); done
  echo $((f - 1))
}

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "source=$SOURCE frames=[$FRAME_ST,$FRAME_ED) cameras=$CAMERAS canvas=${CANVAS_W}x${CANVAS_H}"

# ---------------------------------------------------------------- 1. preprocess
echo "=== [1/4] 可见性预处理 (CoTracker3) ==="
# prepare_processed_sequence.py caches one .npy per camera under
# prepared/camera_visibility, so an interrupted run resumes at the next camera.
python scripts/prepare_processed_sequence.py \
  --source "$SOURCE" \
  --output "$PREPARED" \
  --frame-ed "$FRAMES" \
  --no-point-cloud \
  --preserve-aspect \
  --canvas-width "$CANVAS_W" \
  --canvas-height "$CANVAS_H" \
  --visibility-resolution native \
  --cotracker-root "$REPO/third_party/co-tracker" \
  --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth"
ls -lh "$PREPARED/visibility.npz"
# The prepared dataset must not carry a seed cloud.
if [[ -e "$PREPARED/image_white/points3d.ply" ]]; then
  echo "ERROR: the prepared dataset carries a points3d.ply" >&2
  exit 1
fi

# ---------------------------------------------------------------- 2. training
# The motion and appearance stages are run separately.  train.py drives both
# from one --skip_frame value, but the appearance stage needs its own
# checkpoint to restore, so a crash inside one stage cannot be resumed by the
# other.  Splitting them gives each stage its own resume point.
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
  echo "=== [2/4] 外观阶段训练 (skip_frame=$ASKIP) ==="
  python train.py --stage appearance \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$ASKIP"
else
  echo "=== [2/4] 外观阶段已完成，跳过 ==="
fi
ls "$RUN/motion/track/ckt" | head -3 || true
ls "$RUN/appearance/ckt" | head -3 || true

# ---------------------------------------------------------------- 3. rendering
echo "=== [3/4] 渲染 (${CAMERAS} 个相机) ==="
# render.py refuses to write into an existing directory; the render is a
# derived artefact, so drop a stale one before re-rendering.
rm -rf "$RENDER"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start 0 --camera_end "$CAMERAS" \
  --output_dir "$RENDER"

# ---------------------------------------------------------------- 4. preview
echo "=== [4/4] 正面机位预览视频与相机对照表 ==="
# The videos are encoded through imageio/libx264, NOT through OpenCV's
# cv2.VideoWriter: the 'mp4v' fourcc writes MPEG-4 Part 2, which Chromium
# cannot decode, so such a file loads as an empty or black frame.  libx264
# gives a real avc1 stream that plays everywhere.
python scripts/local/encode_front_videos.py \
  --render-dir "$RENDER" \
  --frames "$FRAMES" \
  --cameras "${FRONT_CAMS[@]}" \
  --fps "$VIDEO_FPS" \
  --fps-accurate 29.97

# One frame of all 32 cameras side by side, so the whole rig can be judged at a
# glance.  make_camera_grid.py globs a whole directory, so it gets a directory
# that holds frame 0 only.
GRID_DIR="$WORK/grid_frame0"
rm -rf "$GRID_DIR"
mkdir -p "$GRID_DIR"
for f in "$RENDER/render"/0_*.png; do ln -s "$f" "$GRID_DIR/$(basename "$f")"; done
python scripts/local/make_camera_grid.py \
  --render-dir "$GRID_DIR" \
  --gt-dir "$RENDER/gt" \
  --out "$WORK/camera_grid.png" --cols 8 --title "TaoGS caiyunzhuiyue frames 0-9, frame 0, 32 cameras"
rm -rf "$GRID_DIR"

echo "=== $(date) 完成 ==="
ls -lh "$RENDER"/*.mp4
echo "输出目录: $WORK"
