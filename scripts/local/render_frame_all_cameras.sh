#!/bin/bash
# Render every camera view of a single frame from a finished TaoGS run.
#
#   python render.py -m <run> --stage appearance \
#     --frame_st 0 --frame_ed 1 --camera_start 0 --camera_end 32
#
# The main pipeline renders only the first four cameras (CAMERAS=4), which is
# enough for a quick look but not for judging how the model holds up around
# the whole capture rig.  This script renders one frame across all 32
# cameras of the caiyunzhuiyue sequence.
#
# render.py refuses to write into an existing directory, so the output root
# is a fresh one; a stale one is removed first.
#SBATCH --job-name=cy_f0_all
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/caiyun_0_10/logs/render_all_%j.log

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
WORK="$REPO/output/caiyun_0_10"
RUN="$WORK/run"
OUT="$WORK/render_frame0_all"
FRAME=${FRAME:-0}
CAMERAS=${CAMERAS:-32}

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "frame=$FRAME cameras=$CAMERAS out=$OUT"

# render.py refuses to write into an existing directory; the render is a
# derived artefact, so drop a stale one before re-rendering.
rm -rf "$OUT"
python render.py -m "$RUN" --stage appearance \
  --frame_st "$FRAME" --frame_ed $((FRAME + 1)) \
  --camera_start 0 --camera_end "$CAMERAS" \
  --output_dir "$OUT"

echo "=== $(date) 完成 ==="
echo "render: $(ls "$OUT/render" | wc -l) images"
echo "gt:     $(ls "$OUT/gt" | wc -l) images"
echo "输出目录: $OUT"
