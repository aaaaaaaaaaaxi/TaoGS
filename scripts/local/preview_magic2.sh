#!/bin/bash
# Build the review sheet and the camera-0 video for the 4K_Actor1_Magic_2 run.
#SBATCH --job-name=mg2_prev
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/mg2_prev_%j.log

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
WORK="$REPO/output/taogs_magic2"
FRAMES=${FRAMES:-234}

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

echo "=== job=$SLURM_JOB_ID node=$(hostname) $(date) ==="

python scripts/local/make_preview.py \
  --render-dir "$WORK/render/render" \
  --out "$WORK/final_preview" \
  --sheet-pairs "0:0,60:0,120:0,180:0,230:0,0:1,0:2,0:3" \
  --video-frames 0 "$FRAMES" --video-camera 0 --fps 10

echo "=== 完成 $(date) ==="
ls -la "$WORK/final_preview"
