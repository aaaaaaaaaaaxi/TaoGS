#!/bin/bash
# Render the appearance checkpoints that are already trained.
#SBATCH --job-name=taogs_app
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/huangmeixi_870_999/logs/appprev_%j.log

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
FRAMES=34          # appearance checkpoints currently available (0..33)

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

echo "=== job=$SLURM_JOB_ID node=$(hostname) $(date) ==="

rm -rf "$WORK/app_render"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start 0 --camera_end 4 \
  --output_dir "$WORK/app_render"

python "$REPO/scripts/local/make_preview.py" \
  --render-dir "$WORK/app_render/render" \
  --out "$WORK/app_preview" \
  --sheet-pairs 0:0,8:0,16:0,24:0,32:0,0:1,0:2,0:3 \
  --video-frames 0 "$FRAMES" --video-camera 0 --fps 6

echo "=== done $(date) ==="
ls -la "$WORK/app_preview"
