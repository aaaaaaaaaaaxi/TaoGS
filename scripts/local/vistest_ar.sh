#!/bin/bash
# Validate --preserve-aspect together with --visibility-resolution native.
#
# The letterboxed canvas and the native CoTracker input use a different
# pixel mapping than the stretched case (uniform scale plus a 222 px offset),
# so the combination has to be checked on its own.  The prepared frames must
# be byte-identical between the two visibility modes, and the visibility
# tensor must stay aligned with the 81x144 grid.
#SBATCH --job-name=vistest_ar
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/vistest/logs/vistest_ar_%j.log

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
  echo "=== --preserve-aspect --visibility-resolution $MODE ==="
  rm -rf "$OUT/ar_$MODE"
  python scripts/prepare_processed_sequence.py \
    --source "$SRC" \
    --output "$OUT/ar_$MODE" \
    --frame-ed 3 \
    --camera-selection "$OUT/camsel.json" \
    --preserve-aspect \
    --visibility-resolution "$MODE" \
    --cotracker-root "$REPO/third_party/co-tracker" \
    --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth"
done

echo "=== 对比 ==="
python - <<'PY'
import os
import numpy as np
from PIL import Image

ROOT = "/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/vistest"
a = np.load(os.path.join(ROOT, "ar_canvas", "visibility.npz"))["arr_0"]
b = np.load(os.path.join(ROOT, "ar_native", "visibility.npz"))["arr_0"]
print("visibility shape  canvas=%s  native=%s" % (a.shape, b.shape))
print("逐元素相同比例 %.3f%%   不同元素 %d / %d" % ((a == b).mean() * 100,
                                                     int((a != b).sum()), a.size))
worst = 0
for frame in range(3):
    for cam in ("00", "03"):
        p1 = os.path.join(ROOT, "ar_canvas", "image_white", str(frame), cam + ".png")
        p2 = os.path.join(ROOT, "ar_native", "image_white", str(frame), cam + ".png")
        i1 = np.array(Image.open(p1).convert("RGB")).astype(int)
        i2 = np.array(Image.open(p2).convert("RGB")).astype(int)
        assert i1.shape == i2.shape, (i1.shape, i2.shape)
        worst = max(worst, int(np.abs(i1 - i2).max()))
print("准备图最大差异: %d  (必须为 0)" % worst)

# the letterbox padding must be present and pure white
img = np.array(Image.open(os.path.join(ROOT, "ar_native", "image_white", "0", "00.png")).convert("RGB"))
print("准备图尺寸 %s" % (img.shape,))
print("左白边 0..221 纯白: %s   右白边 1697..1919 纯白: %s"
      % (bool((img[:, 0:222] >= 255).all()), bool((img[:, 1697:] >= 255).all())))
import json
tr = json.load(open(os.path.join(ROOT, "ar_native", "image_white", "transforms.json")))
f = tr["frames"][0]
print("transforms 帧0: fl_x=%.4f fl_y=%.4f  fl_x/fl_y=%.5f  cx=%.1f cy=%.1f"
      % (f["fl_x"], f["fl_y"], f["fl_x"] / f["fl_y"], f["cx"], f["cy"]))
PY
echo "=== 完成 ==="
