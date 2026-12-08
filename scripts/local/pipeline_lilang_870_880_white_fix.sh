#!/bin/bash
# TaoGS full pipeline on lilang 870-880 with the frame-0 reconstruction fixes.
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering                              -> render/ + gt/
#
# Source: Video_20260728_344_lilang_new_870_880, built by
# scripts/local/make_white_bg_sequence.py from source frames 870..879
# (LEFT-CLOSED, RIGHT-OPEN) with every transparent pixel composited onto an
# opaque white background and the alpha channel dropped.
#
# WHY THIS RUN EXISTS
# -------------------
# The prepared images of this source are byte-identical to frames 870..879 of
# the 870-999 baseline (output/huangmeixi_870_999/prepared), and the EDGS
# initialisation of both runs has the same md5
# (dense 33e1eab84e0218da, FPS 09e10dc4185efea0).  The input is therefore
# exactly the baseline's, so every difference in the result is caused by the
# code changes below and nothing else.
#
# The changes (all opt-in, all no-ops when the flag is absent):
#
#   --first_frame_scale_cap_mult 3.0
#       The scaling control loss only bounds the scale relative to the running
#       mean, so the bound ratchets upwards with the scales it should contain
#       and a Gaussian can grow into a disc that covers a large part of the
#       frame.  In the baseline 9.9% of the Gaussians ended above 0.01 with a
#       3-sigma screen diameter of 180 px, which is what turns the face into a
#       featureless blob.  This adds an absolute ceiling at three times the
#       median largest axis of the initialisation.
#
#   --first_frame_anchor_weight 1.0
#       The first motion frame has no anchor to a previous frame, so the
#       positions are driven by the image loss alone.  In the baseline the
#       points drifted a median 0.70 (96x their initial spacing) and only
#       7.8% of them were left inside a narrow field-of-view camera.  This
#       adds an L2 pull towards the initialisation.
#
#   --first_frame_sanitize
#       Frames 1+ always sanitise the edge-based densification; the first frame
#       did not, so the children copied the colour of a parent whose green
#       channel was already frozen at zero.
#
#   --densify_child_scale_parent
#       The child scale used to be proportional to the graph edge length, i.e.
#       to how far the motion stage had dragged the points apart.
#
#SBATCH --job-name=lilg_870_880fix
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_870_880_white_fix/logs/pipeline_%j.log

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
WORK="$REPO/output/lilang_870_880_white_fix"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"
SRC="/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new_870_880"
REUSE_PREPARED="$REPO/output/lilang_870_880_white/prepared"
FRAMES=10
CAMERAS=4

# The frame-0 reconstruction fixes.
FIX_ARGS=(
  --first_frame_scale_cap_mult 3.0
  --first_frame_anchor_weight 1.0
  --first_frame_sanitize
  --densify_child_scale_parent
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
# baseline's, so reuse them when they are available: that removes the
# preprocessing from the comparison and guarantees the same input.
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
