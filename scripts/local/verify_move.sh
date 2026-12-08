#!/bin/bash
#SBATCH --job-name=taogs_verify
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/huangmeixi_870_999/logs/verify_%j.log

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

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

echo "=== job=$SLURM_JOB_ID node=$(hostname) $(date) ==="
rm -rf "$WORK/verify_render"
python render.py -m "$WORK/run_870_999" --stage appearance \
  --frame_st 40 --frame_ed 41 --camera_start 0 --camera_end 1 \
  --output_dir "$WORK/verify_render"
echo "=== 产出 ==="
ls -la "$WORK/verify_render/render" "$WORK/verify_render/gt"
echo "=== 完成 $(date) ==="
