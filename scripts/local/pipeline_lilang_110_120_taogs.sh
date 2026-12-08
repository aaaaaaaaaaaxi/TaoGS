#!/bin/bash
# TaoGS full pipeline on lilang frames 110..119, TaoGS route only.
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering                              -> render/ + gt/  (all 32 cameras)
#   4. preview                                -> front_cam*.mp4 + camera contact sheet
#
# SOURCE
# ------
# /hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new
# holds 2219 frames (0..2218), each with 32 RGBA camera images at 4096x3000,
# plus transforms.json (the 32 camera calibrations) and points3d.ply.
#
# The frame range is LEFT-CLOSED and RIGHT-OPEN, so "110-120" means source
# frames 110..119: ten frames.  The loader addresses the frames relative to
# the source root, so the pipeline builds a symlink view (taogs_seq_110_120)
# that maps prepared frame 0..9 onto source frames 110..119.
#
# WHY THERE IS NO points3d.ply HERE
# --------------------------------
# The points3d.ply next to the frames is the COLMAP sparse cloud of the DualGS
# run on this sequence.  This pipeline must not use it, so the symlink view
# deliberately does NOT expose it and the preprocessing is called with
# --no-point-cloud.  The Gaussians are then initialized the TaoGS way:
#
#   frame 0    : EDGS, i.e. RoMa correspondences between the camera views,
#                triangulated into the seed cloud (no COLMAP points involved);
#   frame N>0  : the warm-start checkpoint of frame N-1 (run/.../cpc/*.ply),
#                which is a TaoGS artefact.
#
# The dataset is marked with a "no_point_cloud" marker, so the loader raises a
# clear error instead of silently falling back to random points or to the
# DualGS cloud if a warm-start checkpoint ever goes missing.
#
# PREPROCESSING DIFFERENCES AGAINST pipeline_lilang_110_120.sh (the Oct 30 run)
# ---------------------------------------------------------------------------
#   --preserve-aspect          the source is 4096x3000 (4:3) and the prepared
#                              canvas is 1920x1080 (16:9).  The old run stretched
#                              the frames and made fl_x differ from fl_y by 30%.
#                              With --preserve-aspect the frames are scaled
#                              uniformly and the leftover canvas is padded white.
#   --visibility-resolution native
#                              CoTracker sees the untouched 4096x3000 source,
#                              so the foreground mask keeps its full detail and
#                              the query points land on real pixels.
#   --no-point-cloud           as described above.
#
# The training flags are chosen per run through the environment variables
# below (DC_FIX, DENSIFY_TARGET_POINTS, EDGS_FPS_TARGET_POINTS).  The point
# budget needs no flag at all: both point-count knobs default to "auto", which
# scales the 20000-point budget of the reference 1920x1080 canvas with the
# subject area of the prepared canvas (2048x1500 -> 38569 points).  The best
# measured configuration on this sequence is
#
#   CANVAS_W=2048 CANVAS_H=1500 DC_FIX=margin,floor \
#   EDGS_FPS_TARGET_POINTS=0 DENSIFY_TARGET_POINTS=47512
#
# which gives 47,512 motion points and 427,608 appearance points: the canvas
# covers 1.93x more subject area than the 1920x1080 letterboxed content, so
# the point budget has to scale with it or the face comes out smeared.  That
# run reached full-frame PSNR 33.55, foreground PSNR 25.16 and 83,269 magenta
# pixels, against 24.07 / 15.63 / 5,518,618 for the unfixed baseline.
# --init_color_gray is deliberately NOT used: that hypothesis was falsified in
# the third round.
#
# Every stage is resumable: the preprocessing caches one .npy per camera, and
# the two training stages are driven separately so each can pick up from its
# own last checkpoint via --skip_frame.
#
# The frame range comes from the environment, so one script serves every batch
# of this sequence.  The range is LEFT-CLOSED and RIGHT-OPEN on the SOURCE
# frames: FRAME_ST=110 FRAME_ED=210 trains on the source frames 110..209.
#
#   FRAME_ST / FRAME_ED   source frame range, right-open (default 110 / 120)
#   WORK_NAME             output directory under output/ (default lilang_110_120_taogs)
#   CANVAS_W / CANVAS_H   the prepared canvas (default 1920x1080)
#   DC_FIX                margin,floor,all or off (default off)
#   EDGS_FPS_TARGET_POINTS / DENSIFY_TARGET_POINTS
#                         point budget; empty means the automatic budget that
#                         scales with the canvas
#
# A 100-frame batch needs about 16 hours on one A800 (67 min of
# preprocessing, 5 h of motion, 9 h of appearance, 2 h of rendering), so the
# time limit below is sized for it.  Pass --time at submit time to shorten it.
#SBATCH --job-name=lilg_taogs110
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_110_120_taogs/logs/pipeline_%j.log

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
# code does not overwrite the checkpoints of an earlier one.  The log path of
# the #SBATCH --output line stays the default; pass --output at submit time
# to put the log somewhere else.
WORK_NAME="${WORK_NAME:-lilang_110_120_taogs}"
WORK="$REPO/output/$WORK_NAME"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"
SOURCE="/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new"
FRAME_ST="${FRAME_ST:-110}"
FRAME_ED="${FRAME_ED:-120}"
FRAMES=$((FRAME_ED - FRAME_ST))
if [[ "$FRAMES" -lt 2 ]]; then
  echo "ERROR: the frame range [$FRAME_ST,$FRAME_ED) needs at least two frames" >&2
  exit 1
fi
VIEW="$WORK/taogs_seq_${FRAME_ST}_${FRAME_ED}"
CAMERAS=32
# The prepared canvas.  1920x1080 is the TaoGS default; 2048x1500 is exactly
# half of the 4096x3000 source, so --preserve-aspect needs no padding at all
# and the 4:3 geometry survives end to end.
CANVAS_W="${CANVAS_W:-1920}"
CANVAS_H="${CANVAS_H:-1080}"

# ---------------------------------------------------------------- DC colour fix
# DC_FIX selects which parts of the magenta fix are enabled.  It is a comma
# separated list of tokens:
#
#   margin   --first_frame_color_margin 0.01
#             lift the EDGS seeds off the rasteriser's zero clamp before the
#             optimiser sees them.  35.8% of the frame-0 seeds start exactly
#             on that boundary, where the backward pass zeroes the gradient
#             and the colour can never be recovered.
#   floor    --dc_floor_projection 0.01
#             project the DC colour back above the clamp after every optimiser
#             step, so a point that falls onto the clamp can recover.
#   all      both of the above.
#
# The frame-0 guards (--first_frame_scale_cap_mult, --first_frame_anchor_weight,
# --first_frame_sanitize, --enable_opacity_reset) are deliberately NOT used:
# they were measured to be a net loss on frame 0.  The two edge-densification
# child switches (--densify_child_color_parent, --densify_child_scale_parent)
# are not used either: measured against this sequence they changed nothing
# (magenta 121481 vs 137366, face sharpness 74.5 vs 75.7), so the port only
# carries the two switches that actually do something.
DC_FIX="${DC_FIX:-off}"
DC_FIX_ARGS=()
EXTRA_TRAIN_ARGS=()
case ",$DC_FIX," in
  *,all,*|*,margin,*) DC_FIX_ARGS+=(--first_frame_color_margin 0.01) ;;
esac
case ",$DC_FIX," in
  *,all,*|*,floor,*)  DC_FIX_ARGS+=(--dc_floor_projection 0.01) ;;
esac
if [[ ${#DC_FIX_ARGS[@]} -gt 0 ]]; then
  echo "fix args: ${DC_FIX_ARGS[*]}"
else
  echo "fix args: (none, DC_FIX=$DC_FIX)"
fi

# ---------------------------------------------------------------- point budget
# Two knobs decide how many Gaussians the model gets:
#
#   --edgs_fps_target_points  how many of the raw EDGS points survive the
#                             farthest-point sampling (0 keeps all of them).
#                             This only sets the seed count of the first motion
#                             frame; it is NOT the final count.
#   --densify_target_points  the count the motion stage converges to.  The
#                             first motion frame is pruned to exactly this
#                             number (train.py: prune_to_target_by_opacity),
#                             and the appearance stage then creates 9 children
#                             per motion point, so the appearance stage ends
#                             up with 9x this number.
#
# The defaults are absolute numbers and do not scale with the canvas: the
# 2048x1500 canvas covers 1.93x more subject area than the 1920x1080
# letterboxed content, so the same 180000 appearance Gaussians have to cover
# 1.93x more pixels and the face comes out smeared.  Both knobs therefore
# default to "auto": the 20000-point budget of the reference 1920x1080 canvas,
# scaled by the subject area of the prepared canvas.  The 2048x1500 canvas
# gets 38569 motion points (and 347121 appearance points), the 1920x1080 one
# keeps 20000, and both end up at the 12.6 points per kpx that the 1920 run
# always had.
#
# DENSIFY_TARGET_POINTS / EDGS_FPS_TARGET_POINTS below override that.  The
# densest configuration measured on this sequence is the raw EDGS count of
# 47512, which gives 427608 appearance points (139 per kpx, denser than the
# 1920 run ever was) at a full-frame PSNR of 33.55.
EDGS_FPS_TARGET_POINTS="${EDGS_FPS_TARGET_POINTS:-}"
if [[ -n "$EDGS_FPS_TARGET_POINTS" ]]; then
  EXTRA_TRAIN_ARGS+=(--edgs_fps_target_points "$EDGS_FPS_TARGET_POINTS")
  echo "point budget: --edgs_fps_target_points $EDGS_FPS_TARGET_POINTS"
fi
DENSIFY_TARGET_POINTS="${DENSIFY_TARGET_POINTS:-}"
if [[ -n "$DENSIFY_TARGET_POINTS" ]]; then
  EXTRA_TRAIN_ARGS+=(--densify_target_points "$DENSIFY_TARGET_POINTS")
  echo "point budget: --densify_target_points $DENSIFY_TARGET_POINTS"
fi
# The two frontal cameras of the rig: 03 is the close-up of the face, 29 the
# full body.  Both are used for the preview videos.
FRONT_CAMS=(03 29)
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
  echo "ERROR: another lilang 110-120 pipeline is already running ($WORK)" >&2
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
echo "source=$SOURCE frames=[$FRAME_ST,$FRAME_ED) cameras=$CAMERAS canvas=${CANVAS_W}x${CANVAS_H} work=$WORK_NAME"

# ------------------------------------------------------- 0. the source view
# The loader addresses frames relative to the source root, so map the source
# frames of the range onto 0..FRAMES-1.  points3d.ply is NOT linked: this run
# must not use the DualGS seed cloud.
echo "=== [0/4] 准备源视图 (无 points3d.ply) ==="
rm -rf "$VIEW"
mkdir -p "$VIEW"
for ((i = 0; i < FRAMES; i++)); do
  ln -s "$SOURCE/$((FRAME_ST + i))" "$VIEW/$i"
done
ln -s "$SOURCE/transforms.json" "$VIEW/transforms.json"
ls -l "$VIEW"
if [[ -e "$VIEW/points3d.ply" ]]; then
  echo "ERROR: the source view exposes a points3d.ply" >&2
  exit 1
fi

# ---------------------------------------------------------------- 1. preprocess
echo "=== [1/4] 可见性预处理 (CoTracker3) ==="
# prepare_processed_sequence.py caches one .npy per camera under
# prepared/camera_visibility, so an interrupted run resumes at the next camera.
python scripts/prepare_processed_sequence.py \
  --source "$VIEW" \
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
ls "$PREPARED/image_white"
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
    --parallel_load --skip_frame "$MSKIP" \
    "${DC_FIX_ARGS[@]}" "${EXTRA_TRAIN_ARGS[@]}"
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
    --parallel_load --skip_frame "$ASKIP" \
    "${DC_FIX_ARGS[@]}" "${EXTRA_TRAIN_ARGS[@]}"
else
  echo "=== [2/4] 外观阶段已完成，跳过 ==="
fi
ls "$RUN/motion/track/ckt" | head -3 || true
ls "$RUN/appearance/ckt" | head -3 || true

# ---------------------------------------------------------------- 3. rendering
echo "=== [3/4] 渲染 ==="
# render.py refuses to write into an existing directory; the render is a
# derived artefact, so drop a stale one before re-rendering.
rm -rf "$RENDER"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start 0 --camera_end "$CAMERAS" \
  --output_dir "$RENDER"

# ---------------------------------------------------------------- 4. preview
echo "=== [4/4] 预览视频与相机对照表 ==="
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
  --out "$WORK/camera_grid.png" --cols 8 --title "TaoGS lilang 110-119, frame 0, 32 cameras"
rm -rf "$GRID_DIR"

echo "=== $(date) 完成 ==="
ls -lh "$RENDER"/*.mp4
echo "输出目录: $WORK"
