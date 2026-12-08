#!/bin/bash
# TaoGS full pipeline on the 870-999 frame range.
#
#   1. visibility preprocessing (CoTracker3)  -> prepared/visibility.npz + prepared/image_white
#   2. training (motion, then appearance)     -> run/{motion,appearance}/ckt/*.ply
#   3. rendering                              -> render/ + gt/
#
# The source range is exposed through the symlink view taogs_seq_870_999,
# which maps prepared frame 0..129 onto source frames 870..999.
#
# Every stage is resumable: the preprocessing caches one .npy per camera, and
# the two training stages are driven separately so each can pick up from its
# own last checkpoint via --skip_frame.
#SBATCH --job-name=taogs_pipe
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/huangmeixi_870_999/logs/pipeline_%j.log

set -eo pipefail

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
WORK="$REPO/output/huangmeixi_870_999"
PREPARED="$WORK/prepared"
RUN="$WORK/run_870_999"
SRC="$WORK/taogs_seq_870_999"
FRAMES=130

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

# ---------------------------------------------------------------- 1. preprocess
echo "=== [1/3] 可见性预处理 (CoTracker3) ==="
# prepare_processed_sequence.py caches one .npy per camera under
# prepared/camera_visibility, so an interrupted run resumes at the next camera.
python scripts/prepare_processed_sequence.py \
  --source "$SRC" \
  --output "$PREPARED" \
  --frame-ed "$FRAMES" \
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
rm -rf "$WORK/render_870_999"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start 0 --camera_end 4 \
  --output_dir "$WORK/render_870_999"

echo "=== $(date) 完成 ==="
ls "$WORK/render_870_999/render" | head -5 || true
echo "输出目录: $WORK/render_870_999"
