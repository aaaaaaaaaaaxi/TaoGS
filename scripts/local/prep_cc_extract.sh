#!/bin/bash
# Prepare 4K_Actor2_Change_Clothes_1 for TaoGS, stage 1/3: extract the 4K frames.
#
# CPU bound (PNG encoding of every frame of every camera), so it runs on the
# CPU partition instead of holding a GPU.
#SBATCH --job-name=cc_extract
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/cc_extract_%j.log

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
nproc

python scripts/local/magic2_extract.py --workers "$SLURM_CPUS_PER_TASK" --frames "$FRAMES"

echo "=== 抽帧完成 $(date) ==="
echo "帧数: $(ls "$REPO/output/taogs_change_clothes/raw" | wc -l)"
du -sh "$REPO/output/taogs_change_clothes/raw"
