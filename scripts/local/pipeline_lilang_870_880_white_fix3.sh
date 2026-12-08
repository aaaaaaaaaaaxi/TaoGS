#!/bin/bash
# TaoGS full pipeline on lilang 870-880, third fix round.
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering                              -> render/ + gt/
#
# WHY THIS RUN EXISTS
# -------------------
# The second round (output/lilang_870_880_white_fix2, job 14181064) fixed the
# frame-0 collapse: the anchor now holds the points (drift 0.0 instead of 96
# point spacings), the colour clamp is completely gone (R/G/B clamp rate
# 0.00%, the minimum green of the model is exactly the projection floor), and
# the magenta dropped from 18.0% to 14.0%.
#
# But the *source* of the problem was never touched: the EDGS initialisation
# samples the colour of the source pixel, and on the saturated red garment
# that green channel is exactly zero -- exactly the value the rasteriser
# clamps.  51% of the seeds started within 2.55/255 of that boundary, and
# training pushed 70% of them across it, where the backward pass hands the
# channel a zero gradient and the colour is lost for good.
#
# DualGS never had that problem because it does not sample the image at all:
# it starts from the shared points3d.ply, whose 100000 points are all exactly
# (127, 127, 127) -- a neutral grey, 0.498 away from the clamp.
#
# This run does the same: --init_color_gray starts every EDGS seed from that
# same neutral grey.  The only difference to the second round is that single
# switch, so the comparison is a clean single-variable experiment.
#
# The changes (all opt-in, all no-ops when the flag is absent):
#
#   --first_frame_scale_cap_mult 3.0
#   --first_frame_anchor_weight 1.0
#   --first_frame_sanitize
#   --densify_child_scale_parent
#   --first_frame_color_margin 0.01
#   --enable_opacity_reset
#   --dc_floor_projection 0.01
#   --init_color_gray              <- the new one, this round only
#
# The prepared images are byte-identical to the ones of the previous rounds, so
# the input is exactly the same and every difference in the result is caused by
# the code changes and nothing else.
#
#SBATCH --job-name=lilg_870_880fix3
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_870_880_white_fix3/logs/pipeline_%j.log

set -eo pipefail
# The pipeline records its own path so that train.py can store it in
# the run manifest next to the commit the run was trained with.
export TAOGS_PIPELINE_SCRIPT="${BASH_SOURCE[0]}"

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
WORK="$REPO/output/lilang_870_880_white_fix3"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"
SRC="/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new_870_880"
REUSE_PREPARED="$REPO/output/lilang_870_880_white/prepared"
FRAMES=10
CAMERAS=4

# Every fix of the second round plus the grey initialisation of this round.
FIX_ARGS=(
  --first_frame_scale_cap_mult 3.0
  --first_frame_anchor_weight 1.0
  --first_frame_sanitize
  --densify_child_scale_parent
  --first_frame_color_margin 0.01
  --enable_opacity_reset
  --dc_floor_projection 0.01
  --init_color_gray
)

# The cluster's conda base ships gcc activation scripts whose compiler backend
# was stripped from the image, so they dereference unset variables
# (CONDA_BACKUP_HOST, _CONDA_PYTHON_SYSCONFIGDATA_NAME_USED, ...).  Under
# `set -u` that aborts the job, so relax it just around the activation.
set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

export TAOGS_RUN_ROOT_PRECHECKED=1

last_ckt() {
  local dir="$1" f=0
  [[ -d "$dir" ]] || { echo -1; return; }
  while [[ -f "$dir/point_cloud_${f}.ply" ]]; do f=$((f + 1)); done
  echo $((f - 1))
}

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "source=$SRC frames=$FRAMES cameras=$CAMERAS"
echo "fix args: ${FIX_ARGS[*]}"

# ---------------------------------------------------------------- 1. preprocess
# The prepared images of the white 870-880 source are byte-identical to the
# ones of the previous rounds, so reuse them when they are available: that
# removes the preprocessing from the comparison and guarantees the same input.
if [[ -d "$REUSE_PREPARED/image_white" && ! -d "$PREPARED/image_white" ]]; then
  echo "=== [1/3] 复用已验证的准备图 $REUSE_PREPARED ==="
  mkdir -p "$WORK"
  cp -a "$REUSE_PREPARED" "$PREPARED"
else
  echo "=== [1/3] 可见性预处理 (CoTracker3) ==="
  python scripts/prepare_processed_sequence.py \
    --source "$SRC" \
    --output "$PREPARED" \
    --frame-ed "$FRAMES" \
    --cotracker-root "$REPO/third_party/co-tracker" \
    --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth"
fi
ls -lh "$PREPARED/visibility.npz"

# ---------------------------------------------------------------- 2. training
MSKIP=$(last_ckt "$RUN/motion/track/ckt")
if [[ "$MSKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/3] 运动阶段训练 (skip_frame=$MSKIP) ==="
  python train.py --stage motion \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$MSKIP" "${FIX_ARGS[@]}"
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
    --parallel_load --skip_frame "$ASKIP" "${FIX_ARGS[@]}"
else
  echo "=== [2/3] 外观阶段已完成，跳过 ==="
fi
ls "$RUN/motion/track/ckt" | head -3 || true
ls "$RUN/appearance/ckt" | head -3 || true

# ---------------------------------------------------------------- 3. rendering
echo "=== [3/3] 渲染 ==="
rm -rf "$RENDER"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start 0 --camera_end "$CAMERAS" \
  --output_dir "$RENDER"

echo "=== $(date) 完成 ==="
ls "$RENDER/render" | head -5 || true
echo "输出目录: $RENDER"
