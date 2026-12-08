#!/bin/bash
# Physical diagnosis of the EDGS reprojection gate: threshold ladder +
# angular parallax of every triangulated candidate.
#
#SBATCH --job-name=edgs_geom
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/edgs_probe/logs/geom_%j.log
set -eo pipefail
REPO=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
OUT=$REPO/output/edgs_probe
mkdir -p "$OUT/logs"
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
set +u; conda activate taogs; set -u
cd "$REPO"

python scripts/local/probe_edgs_geom.py --dataset lilang --all --seed 0 \
  --transforms "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white/transforms.json" \
  --images    "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white/0" \
  --out "$OUT/geom_lilang.json"

python scripts/local/probe_edgs_geom.py --dataset magic2 --all --seed 0 \
  --transforms "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white/transforms.json" \
  --images    "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white/0" \
  --out "$OUT/geom_magic2.json"

echo "=== DONE ==="
