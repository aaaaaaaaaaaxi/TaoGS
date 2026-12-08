#!/bin/bash
# A/B test for the first-frame appearance initialization.
#
# Question: does `sanitize_new_points=True` on the first-frame
# `edge_based_densify` call (train.py:690) fix the washed-out / holed face
# seen in the 870-999 run?
#
# Method: both arms reuse the SAME finished motion stage and the SAME source
# data, and train the appearance stage over the same frame range.  The only
# difference is the `--sanitize_new_points` flag.  A control arm is required
# because the existing 870-999 run used --frame_ed 130, which changes
# `rest_iters` for the later frames.
#
# The 870-999 range is used on purpose: frame 0 of that range is the
# close-up camera (cam3) where the artefact is at its worst.
#
#SBATCH --job-name=ab_sanitize
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_ab/logs/ab_%j.log

set -eo pipefail

# Slurm copies the batch script into /var/spool, so BASH_SOURCE cannot be
# used to locate the repo.  Prefer the submission directory, then the
# invocation directory, then the script's own location.
REPO=""
for _cand in "${SLURM_SUBMIT_DIR:-}" "$PWD" "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd || true)"; do
  if [[ -n "$_cand" && -f "$_cand/render.py" ]]; then REPO="$_cand"; break; fi
done
if [[ -z "$REPO" ]]; then
  echo "ERROR: cannot locate the TaoGS repo root (render.py not found)" >&2
  exit 1
fi
REPO="$(cd "$REPO" && pwd)"
export REPO

WORK="$REPO/output/lilang_ab"
SRC="$REPO/output/huangmeixi_870_999/prepared/image_white"
FLOW="$REPO/output/huangmeixi_870_999/prepared/visibility.npz"
MOTION="$REPO/output/huangmeixi_870_999/run_870_999/motion/track"
FRAMES=6
CAMERAS=4
mkdir -p "$WORK/logs"

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

export TAOGS_RUN_ROOT_PRECHECKED=1

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "source=$SRC flow=$FLOW motion=$MOTION frames=$FRAMES cameras=$CAMERAS"

run_arm() {
  local tag="$1"; shift
  local root="$WORK/$tag"
  echo "=== [$(date '+%F %T')] ARM=$tag  args: $* ==="
  rm -rf "$root" "$WORK/${tag}_render"
  python train.py --stage appearance \
    -s "$SRC" -m "$root" \
    --motion_folder "$MOTION" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$FLOW" --parallel_load "$@"
  python render.py -m "$root" --stage appearance \
    --frame_st 0 --frame_ed "$FRAMES" \
    --camera_start 0 --camera_end "$CAMERAS" \
    --output_dir "$WORK/${tag}_render"
  echo "=== [$(date '+%F %T')] ARM=$tag 完成 ==="
}

run_arm control
run_arm treat --sanitize_new_points

echo "=== [$(date '+%F %T')] A/B 汇总 ==="
python - <<'PY'
import os
import numpy as np
from PIL import Image

ROOT = os.path.join(os.environ["REPO"], "output", "lilang_ab")
CAMERAS = 4

def psnr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mse = ((a - b) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0

rows = {}
for tag in ("control", "treat"):
    d = os.path.join(ROOT, f"{tag}_render")
    for f in range(6):
        for c in range(CAMERAS):
            g = os.path.join(d, "gt", f"{f}_{c}.png")
            r = os.path.join(d, "render", f"{f}_{c}.png")
            if not (os.path.exists(g) and os.path.exists(r)):
                continue
            with Image.open(g) as gi, Image.open(r) as ri:
                rows.setdefault((f, c), {})[tag] = psnr(gi.convert("RGB"), ri.convert("RGB"))

print(f"{'frame/cam':<12}{'control':>10}{'treat':>10}{'delta':>10}")
for key in sorted(rows):
    rec = rows[key]
    if "control" in rec and "treat" in rec:
        d = rec["treat"] - rec["control"]
        flag = "  <-- 改善" if d > 0.5 else ("  <-- 变差" if d < -0.5 else "")
        print(f"{key[0]}/{key[1]:<10}{rec['control']:10.2f}{rec['treat']:10.2f}{d:+10.2f}{flag}")
for tag in ("control", "treat"):
    vals = [v[tag] for v in rows.values() if tag in v]
    if vals:
        print(f"{tag} 总体均值 PSNR = {np.mean(vals):.2f} dB  (n={len(vals)})")
PY

echo "=== [$(date '+%F %T')] 全部完成 ==="
ls -la "$WORK" || true
