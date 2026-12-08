#!/bin/bash
# Render the control run: the ORIGINAL upstream code, the same white
# background input, and the colour sampled from the source pixel (no grey
# initialisation).  That is the "before" of the grey-initialisation
# experiment; without it there is nothing to compare the new run against.
#
# The control only trained the appearance stage up to frame 7, so only frames
# 0..7 are rendered.
#
#SBATCH --job-name=lilg_ctrl_rnd
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/lilg_ctrl_render_%j.log

set -eo pipefail

REPO="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS_grayonly"
MAIN="/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"
RUN="$MAIN/output/lilang_870_880_white/run"
PREPARED="$MAIN/output/lilang_870_880_white/prepared/image_white"
RENDER="$MAIN/output/lilang_870_880_white/render_control"

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
echo "run=$RUN"
echo "appearance ckpts: $(ls "$RUN/appearance/ckt" | wc -l)"

if [[ -d "$RENDER" ]]; then
  echo "渲染目录已存在，跳过: $RENDER"
  exit 0
fi

python render.py -m "$RUN" --stage appearance \
  -s "$PREPARED" \
  --frame_st 0 --frame_ed 8 \
  --camera_start 0 --camera_end 4 \
  --output_dir "$RENDER"

echo "=== $(date) 完成 ==="
ls "$RENDER/render" | head -5 || true
