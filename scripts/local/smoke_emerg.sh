#!/bin/bash
#SBATCH --job-name=taogs_smoke
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/smoke_%j.log

source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
cd /hpc2hdd/home/ntang745/workspace_gaussian/TaoGS

echo "=== job $SLURM_JOB_ID on $(hostname) ==="
echo "CUDA_HOME=$CUDA_HOME"
which nvcc && nvcc --version | tail -2
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

python /hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/gpu_smoke.py
echo "=== exit=$? ==="
