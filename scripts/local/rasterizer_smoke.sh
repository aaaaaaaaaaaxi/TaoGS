#!/bin/bash
# GPU smoke test for the TaoGS rasterizer extension.
#
# Used as a Slurm dependency: the real training job only starts when this
# job has succeeded, so a broken extension is caught in two minutes instead
# of after a queue wait.
#
#SBATCH --job-name=raster_smoke
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00

set -eo pipefail
REPO=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
python scripts/local/rasterizer_smoke.py
