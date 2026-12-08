#!/bin/bash
# Prepare 4K_Actor2_Change_Clothes_1 for TaoGS, stage 2/3: background matting.
#
# GPU bound: BackgroundMattingV2 (resnet50 backbone + sampling refiner) runs
# over every camera of every frame.  The model is loaded once for the whole
# sequence instead of once per frame.
#SBATCH --job-name=cc_matte
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/cc_matte_%j.log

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
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

python scripts/local/magic2_matte.py --frames "$FRAMES" --batch-size "${BATCH:-4}"

echo "=== 抠像完成 $(date) ==="
echo "帧数: $(ls "$REPO/output/taogs_change_clothes/com" | wc -l)"
du -sh "$REPO/output/taogs_change_clothes/com"
