#!/bin/bash
# Validate the --visibility-resolution native mapping.
#
# Both variants read the same source and must produce byte-identical prepared
# frames; only the visibility tensor may differ, because CoTracker then sees
# the source resolution instead of the 1920x1080 canvas.
#SBATCH --job-name=vistest
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/vistest/logs/vistest_%j.log

set -eo pipefail
REPO=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
SRC=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new_870_880
OUT="$REPO/output/vistest"

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

for MODE in canvas native; do
  echo "=== 预处理 --visibility-resolution $MODE ==="
  rm -rf "$OUT/$MODE"
  python scripts/prepare_processed_sequence.py \
    --source "$SRC" \
    --output "$OUT/$MODE" \
    --frame-ed 3 \
    --camera-selection "$OUT/camsel.json" \
    --visibility-resolution "$MODE" \
    --cotracker-root "$REPO/third_party/co-tracker" \
    --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth"
done

echo "=== 对比 ==="
python - <<'PY'
import os
import numpy as np
from PIL import Image

ROOT = os.path.join(os.environ.get("REPO", "/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"),
                    "output", "vistest")

a = np.load(os.path.join(ROOT, "canvas", "prepared", "visibility.npz"))["arr_0"]
b = np.load(os.path.join(ROOT, "native", "prepared", "visibility.npz"))["arr_0"]
print("visibility shape  canvas=%s  native=%s" % (a.shape, b.shape))
assert a.shape == b.shape, "visibility shape mismatch"
same = (a == b).mean() * 100
diff = int((a != b).sum())
print("可见性: 完全相同比例 %.3f%%  不同元素 %d / %d" % (same, diff, a.size))
print("canvas: 新可见(0) %.4f%%  始终可见(255) %.4f%%" % ((a == 0).mean() * 100, (a == 255).mean() * 100))
print("native: 新可见(0) %.4f%%  始终可见(255) %.4f%%" % ((b == 0).mean() * 100, (b == 255).mean() * 100))

# the prepared frames must be identical between the two modes
worst = 0
for frame in range(3):
    for cam in ("00", "03"):
        p1 = os.path.join(ROOT, "canvas", "prepared", "image_white", str(frame), cam + ".png")
        p2 = os.path.join(ROOT, "native", "prepared", "image_white", str(frame), cam + ".png")
        i1 = np.array(Image.open(p1).convert("RGB")).astype(int)
        i2 = np.array(Image.open(p2).convert("RGB")).astype(int)
        worst = max(worst, int(np.abs(i1 - i2).max()))
print("准备图最大差异: %d  (必须为 0)" % worst)
PY
echo "=== 完成 ==="
