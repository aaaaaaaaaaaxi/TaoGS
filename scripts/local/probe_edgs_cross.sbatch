#!/bin/bash
# Control experiment: keep the same RoMa model, the same images and the same
# sampling, but force every source view to be paired with a camera from a
# *different* post of the rig (azimuth difference > 20 deg) instead of the
# nearest neighbour.
#
# If the low lilang yield is caused by the nearest-neighbour metric picking a
# near-duplicate viewpoint, the forced cross-post pairs must behave like the
# magic2 pairs.  If it is caused by the content, they will not.
#
#SBATCH --job-name=edgs_cross
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/edgs_probe/logs/cross_%j.log
set -eo pipefail
REPO=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
OUT=$REPO/output/edgs_probe
mkdir -p "$OUT/logs"
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
set +u; conda activate taogs; set -u
cd "$REPO"

python scripts/local/probe_edgs_geom.py --dataset lilang --all --seed 0 --pair-mode cross \
  --transforms "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white/transforms.json" \
  --images    "$REPO/output/lilang_110_120_taogs_nofix/prepared/image_white/0" \
  --out "$OUT/geom_lilang_cross.json"

python scripts/local/probe_edgs_geom.py --dataset magic2 --all --seed 0 --pair-mode cross \
  --transforms "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white/transforms.json" \
  --images    "$REPO/output/taogs_magic2_f10_taogs/prepared/image_white/0" \
  --out "$OUT/geom_magic2_cross.json"

echo "=== DONE ==="
