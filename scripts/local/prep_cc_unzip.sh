#!/bin/bash
# Reconstruct the 4K_Actor2_Change_Clothes_1 zip from its split parts and
# extract it next to the parts, mirroring the layout of 4K_Actor1_Magic_2.
#
# The parts are 1 GiB chunks produced by `split`; concatenating them in order
# restores the original archive.
#SBATCH --job-name=cc_unzip
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/cc_unzip_%j.log

set -eo pipefail

SEQ="${SEQ:-/hpc2hdd/home/ntang745/workspace/HiFiHuman/TaoGS_Dataset/TaoGS_Dataset/4K_Actor2_Change_Clothes_1}"
NAME=4K_Actor2_Change_Clothes_1.zip

echo "=== job=$SLURM_JOB_ID node=$(hostname) $(date) ==="
echo "seq=$SEQ"

cd "$SEQ"

if [[ ! -f "$NAME" ]]; then
  echo "=== 合并分片 $(date) ==="
  # partaa, partab, ... in order; the glob keeps that order.
  cat "$NAME".parta* > "$NAME"
fi

echo "=== 校验 zip $(date) ==="
ls -la "$NAME"
unzip -t "$NAME" | tail -3

echo "=== 解压 $(date) ==="
unzip -o -q "$NAME"

echo "=== 结果 $(date) ==="
ls -la "$SEQ"
echo "mp4 数量: $(ls "$SEQ"/data*.mp4 2>/dev/null | wc -l)"
echo "bg 数量: $(ls "$SEQ"/bg/*.png 2>/dev/null | wc -l)"
du -sh "$SEQ"
