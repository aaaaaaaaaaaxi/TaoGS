#!/bin/bash
# Rebuild the TaoGS rasterizer extension after editing its CUDA sources.
#
# The extension lives in third_party/diff-gaussian-rasterization-taming and is
# installed into the conda environment "taogs".  The compute capability flags
# have to cover the A800 (sm_80); the flags below are the ones the original
# build used, so the resulting binary is identical apart from the source edit.
#
# Usage:
#   bash scripts/local/build_rasterizer.sh
#
# NOTE: the installed .so is shared by every job that runs on this cluster, so
# do not rebuild while a training job is in flight -- the appearance stage is a
# separate python process and would pick up the new binary half-way through.
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXT="$REPO/third_party/diff-gaussian-rasterization-taming"

CUDA_HOME="${CUDA_HOME:-/hpc2ssd/softwares/cuda/cuda-11.8}"
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "ERROR: no nvcc under $CUDA_HOME" >&2
  exit 1
fi
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
echo "nvcc: $(nvcc --version | tail -1)"

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u

cd "$EXT"
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export MAX_JOBS=8
python setup.py build_ext --inplace

# The extension is installed as a plain directory in site-packages (pip did
# it), so "setup.py install" would only drop a second copy as an egg whose
# path sits *behind* site-packages in sys.path and would therefore never be
# imported.  Copy the freshly built binary over the installed one instead.
SITE="$(cd /tmp && python -c 'import diff_gaussian_rasterization as d, os; print(os.path.dirname(d.__file__))')"
BUILT="$EXT/build/lib.linux-x86_64-cpython-310/diff_gaussian_rasterization/_C.cpython-310-x86_64-linux-gnu.so"
TARGET="$SITE/_C.cpython-310-x86_64-linux-gnu.so"
if [[ ! -f "$BUILT" ]]; then
  echo "ERROR: the build produced no binary at $BUILT" >&2
  exit 1
fi
if [[ -f "$TARGET" && ! -f "$TARGET.bak" ]]; then
  cp -a "$TARGET" "$TARGET.bak"
  echo "backed up the installed .so to $TARGET.bak"
fi
# Replace atomically: write to a temporary file in the same directory and
# rename it over the target.  A rename swaps the inode, so a process that has
# the old library mapped keeps running against the old code instead of
# faulting in half-written pages.
cp -f "$BUILT" "$TARGET.tmp"
chmod 755 "$TARGET.tmp"
mv -f "$TARGET.tmp" "$TARGET"
echo "installed $TARGET"

# Verify from outside the source tree: the uncompiled package in the cwd
# would otherwise shadow the installed one.
cd /tmp
python - <<'PY'
import diff_gaussian_rasterization as d
from diff_gaussian_rasterization import _C
import hashlib, os
here = hashlib.md5(open(_C.__file__, "rb").read()).hexdigest()
built = hashlib.md5(open(os.path.join(
    "/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/third_party/"
    "diff-gaussian-rasterization-taming/build/lib.linux-x86_64-cpython-310/"
    "diff_gaussian_rasterization/_C.cpython-310-x86_64-linux-gnu.so"), "rb").read()).hexdigest()
print("imported:", _C.__file__)
print("md5 imported=%s built=%s  match=%s" % (here, built, here == built))
assert here == built, "the imported extension is not the one that was just built"
PY
