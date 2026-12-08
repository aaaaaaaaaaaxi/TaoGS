#!/bin/bash
# Prepare 4K_Actor2_Change_Clothes_1 for TaoGS, stage 3/3: undistortion +
# source tree (transforms.json + points3d.ply).
#
# COLMAP's image undistorter can only write RGB, so the remap is computed from
# the camera models and applied to the RGBA frames directly, which keeps the
# alpha channel.  Finally transforms.json and points3d.ply are written.
#SBATCH --job-name=cc_undist
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/cc_undist_%j.log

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
WORK="$REPO/output/taogs_change_clothes"

export TAOGS_SUBJECT="${TAOGS_SUBJECT:-4K_Actor2_Change_Clothes_1}"
FRAMES="${FRAMES:-${TAOGS_FRAMES:-0}}"
if [[ "$FRAMES" == "0" ]]; then
  echo "ERROR: set FRAMES to the clip length (e.g. FRAMES=234)" >&2
  exit 1
fi
export TAOGS_FRAMES="$FRAMES"

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

echo "=== job=$SLURM_JOB_ID node=$(hostname) $(date) ==="
echo "repo=$REPO subject=$TAOGS_SUBJECT frames=$FRAMES"

python scripts/local/magic2_undistort.py --frames "$FRAMES" --workers "$SLURM_CPUS_PER_TASK"
python scripts/local/magic2_finalize.py --frames "$FRAMES"

echo "=== 去畸变完成 $(date) ==="
echo "帧数: $(ls "$WORK/source" | grep -c '^[0-9]*$')"
du -sh "$WORK/source"
ls -la "$WORK/source" | head || true
