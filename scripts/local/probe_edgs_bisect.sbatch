#!/bin/bash
#SBATCH --job-name=edgs_bisc
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/edgs_probe/logs/bisect_%j.log
set -eo pipefail
REPO=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
OUT=$REPO/output/edgs_probe
mkdir -p "$OUT/logs"
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
set +u; conda activate taogs; set -u
cd "$REPO"
python scripts/local/probe_edgs_bisect.py \
  --prepared "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white" \
  --transforms "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white/transforms.json" \
  --out "$OUT/bisect_lilang.json"
python scripts/local/probe_edgs_bisect.py \
  --prepared "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white" \
  --transforms "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white/transforms.json" \
  --out "$OUT/bisect_magic2.json"
echo "=== DONE ==="
