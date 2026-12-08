#!/bin/bash
# TaoGS on lilang 870-880 with the ORIGINAL upstream code, plus one change:
# every EDGS seed starts from a neutral grey instead of the colour of the
# source pixel.
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering                              -> render/ + gt/
#
# WHY THIS RUN EXISTS
# -------------------
# This is the clean test of the initial-colour hypothesis, with every other
# change switched off:
#
#   * the code is the upstream release (commit 4f7bb76) in a separate
#     worktree, not the patched tree.  The only difference is the grey
#     initialisation: utils/corr_init.py gains dc_from_init_color() and
#     train.py gains --init_color_gray.  Nothing else is touched: no anchor
#     fix, no scale cap, no colour margin, no opacity reset, no DC floor
#     projection, no child colour fix.
#
#   * the prepared images are byte-identical to the ones of every other
#     round, so the input is exactly the same.
#
# The earlier rounds found that the frame-0 collapse of the upstream code is
# a chain: the seeds take the colour of the source pixel, on the saturated
# red garment that green channel is exactly zero -- exactly the value the
# rasteriser clamps -- the backward pass then hands that channel a zero
# gradient, the colour is lost for good, the image loss cannot be reduced
# through the colour any more, and the optimiser escapes through the
# geometry: the points drift and the discs grow.
#
# Starting from a neutral grey (127,127,127) -- the colour of the shared
# points3d.ply that DualGS starts from -- removes the first link of that
# chain.  This run says how much of the collapse that is worth on its own,
# with none of the later patches helping.
#
#SBATCH --job-name=lilg_870_880gray
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_870_880_white_grayonly/logs/pipeline_%j.log

set -eo pipefail
# The pipeline records its own path so that train.py can store it in
# the run manifest next to the commit the run was trained with.
export TAOGS_PIPELINE_SCRIPT="${BASH_SOURCE[0]}"

# The code under test: the upstream release plus the grey initialisation.
# It is a separate git worktree of the upstream commit, so the patched tree
# (which lives next to it) can never be picked up by accident.
REPO="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS_grayonly"
if [[ ! -f "$REPO/render.py" ]]; then
  echo "ERROR: the upstream worktree is missing: $REPO" >&2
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

# The patched tree, which only holds the prepared images and the output.
MAIN="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"
WORK="$MAIN/output/lilang_870_880_white_grayonly"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"
SRC="/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new_870_880"
REUSE_PREPARED="$MAIN/output/lilang_870_880_white/prepared"
FRAMES=10
CAMERAS=4

# The ONLY change: start every EDGS seed from a neutral grey.
FIX_ARGS=(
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

last_ckt() {
  local dir="$1" f=0
  [[ -d "$dir" ]] || { echo -1; return; }
  while [[ -f "$dir/point_cloud_${f}.ply" ]]; do f=$((f + 1)); done
  echo $((f - 1))
}

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
echo "代码: $REPO  (git $(cd "$REPO" && git rev-parse --short HEAD) + 灰度初始化)"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "source=$SRC frames=$FRAMES cameras=$CAMERAS"
echo "fix args: ${FIX_ARGS[*]}"

# ---------------------------------------------------------------- 1. preprocess
# The prepared images of the white 870-880 source are byte-identical to the
# ones of every other round, so reuse them: that removes the preprocessing
# from the comparison and guarantees the same input.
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
