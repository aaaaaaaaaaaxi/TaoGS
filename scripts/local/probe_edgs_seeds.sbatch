#!/bin/bash
#SBATCH --job-name=edgs_seed
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/edgs_probe/logs/seeds_%j.log
set -eo pipefail
REPO=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
OUT=$REPO/output/edgs_probe
mkdir -p "$OUT/logs"
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
set +u; conda activate taogs; set -u
cd "$REPO"
for S in 1 2; do
  python scripts/local/probe_edgs_yield.py --dataset lilang --all --seed $S \
    --transforms "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white/transforms.json" \
    --images    "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white/0" \
    --out "$OUT/lilang_seed$S.json"
  python scripts/local/probe_edgs_yield.py --dataset magic2 --all --seed $S \
    --transforms "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white/transforms.json" \
    --images    "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white/0" \
    --out "$OUT/magic2_seed$S.json"
done
echo "=== DONE ==="
