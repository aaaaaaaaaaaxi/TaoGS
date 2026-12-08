#!/bin/bash
# Drop the intermediate frame directories of a prepared TaoGS subject.
#
# `raw` (extracted frames) and `com` (matted frames) are scratch: the
# undistorted `source` tree is what every later stage reads.  For the 4K
# Change_Clothes sequence the two scratch trees hold about 390 GB.
#SBATCH --job-name=cc_clean
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/cc_clean_%j.log

set -eo pipefail

WORK="${WORK:-/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/taogs_change_clothes}"

echo "=== job=$SLURM_JOB_ID node=$(hostname) $(date) ==="
echo "work=$WORK"
du -sh "$WORK"/* 2>/dev/null || true

for d in raw com; do
  if [ -d "$WORK/$d" ]; then
    echo "=== removing $WORK/$d $(date) ==="
    # A plain delete: the desktop runtime's trash helper only moves files
    # inside the same filesystem, which would not free the space.
    rm -rf "$WORK/$d"
  fi
done

echo "=== after cleanup $(date) ==="
du -sh "$WORK"/* 2>/dev/null || true
df -h /hpc2hdd | tail -1
