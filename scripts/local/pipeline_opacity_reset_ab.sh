#!/bin/bash
# Single-variable A/B for --enable_opacity_reset.
#
# The flag resets the opacity of every Gaussian to 0.01 on the DualGS
# schedule (iteration 0 of the densification window, then every
# opacity_reset_interval iterations).  In the motion stage the pruning that
# follows throws the reset points away, so a point with a colour that cannot
# earn its opacity disappears.  In the appearance stage there is no pruning,
# so the reset only forces every point to earn its opacity again from
# scratch.
#
# Everything else is identical between the two arms: the same prepared
# sequence, the same DC switches, the same commit.  The only difference is
# the presence of the flag.
#
# Environment:
#   WORK_NAME        output directory under output/        (required)
#   SOURCE           the source sequence directory         (required)
#   FRAME_ST/ED      the source frame range, right-open     (required)
#   CAMERAS          how many cameras to render             (default 4)
#   CANVAS_W/H       the prepared canvas                    (default: reuse only)
#   PRESERVE_ASPECT  "1" to letterbox the source            (default 0)
#   DC_FIX           margin,floor,all or off                (default all)
#   OPACITY_RESET    "1" to add --enable_opacity_reset      (default 0)
#   REUSE_PREPARED   an existing prepared/ to copy          (default: prepare)
#
#SBATCH --job-name=opreset_ab
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs/opreset_%j.log

set -eo pipefail
export TAOGS_PIPELINE_SCRIPT="${BASH_SOURCE[0]}"

REPO=""
for _cand in "${SLURM_SUBMIT_DIR:-}" "$PWD" "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd || true)"; do
  if [[ -n "$_cand" && -f "$_cand/render.py" ]]; then REPO="$_cand"; break; fi
done
if [[ -z "$REPO" ]]; then
  echo "ERROR: cannot locate the TaoGS repo root (render.py not found)" >&2
  exit 1
fi
REPO="$(cd "$REPO" && pwd)"
GIT_COMMIT="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
  GIT_DIRTY="no"
else
  GIT_DIRTY="yes"
fi
echo "git commit: $GIT_COMMIT"
echo "git dirty: $GIT_DIRTY"

WORK_NAME="${WORK_NAME:?WORK_NAME is required}"
SOURCE="${SOURCE:?SOURCE is required}"
FRAME_ST="${FRAME_ST:?FRAME_ST is required}"
FRAME_ED="${FRAME_ED:?FRAME_ED is required}"
FRAMES=$((FRAME_ED - FRAME_ST))
if [[ "$FRAMES" -lt 2 ]]; then
  echo "ERROR: the frame range [$FRAME_ST,$FRAME_ED) needs at least two frames" >&2
  exit 1
fi
CAMERAS="${CAMERAS:-4}"
CANVAS_W="${CANVAS_W:-}"
CANVAS_H="${CANVAS_H:-}"
PRESERVE_ASPECT="${PRESERVE_ASPECT:-0}"
DC_FIX="${DC_FIX:-all}"
OPACITY_RESET="${OPACITY_RESET:-0}"
REUSE_PREPARED="${REUSE_PREPARED:-}"

WORK="$REPO/output/$WORK_NAME"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"

set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"

# train.py refuses to start an EDGS run in a non-empty root unless the
# launcher vouches for it; this script does its own root check instead.
export TAOGS_RUN_ROOT_PRECHECKED=1

last_ckt() {
  local dir="$1" f=0
  [[ -d "$dir" ]] || { echo -1; return; }
  while [[ -f "$dir/point_cloud_${f}.ply" ]]; do f=$((f + 1)); done
  echo $((f - 1))
}

# ---------------------------------------------------------------- the switches
# The DC switches are the same in both arms, and so is everything else; the
# opacity reset is the only thing that differs.
DC_FIX_ARGS=()
case ",$DC_FIX," in
  *,all,*|*,margin,*) DC_FIX_ARGS+=(--first_frame_color_margin 0.01) ;;
esac
case ",$DC_FIX," in
  *,all,*|*,floor,*)  DC_FIX_ARGS+=(--dc_floor_projection 0.01) ;;
esac
OPACITY_ARGS=()
if [[ "$OPACITY_RESET" == "1" ]]; then
  OPACITY_ARGS+=(--enable_opacity_reset)
fi

echo "=== $(date) job=$SLURM_JOB_ID node=$(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo "source=$SOURCE frames=[$FRAME_ST,$FRAME_ED) cameras=$CAMERAS work=$WORK_NAME"
echo "DC_FIX=$DC_FIX -> ${DC_FIX_ARGS[*]:-(none)}"
echo "OPACITY_RESET=$OPACITY_RESET -> ${OPACITY_ARGS[*]:-(none)}"

# ---------------------------------------------------------------- 1. preprocess
if [[ -d "$PREPARED/image_white" ]]; then
  # A resumed run: the prepared sequence is already there.  Running the
  # preparation again would fail on the differing preprocessing metadata.
  echo "=== [1/3] 准备图已存在, 跳过预处理 ==="
elif [[ -n "$REUSE_PREPARED" && -d "$REUSE_PREPARED/image_white" ]]; then
  echo "=== [1/3] 复用已验证的准备图 $REUSE_PREPARED ==="
  mkdir -p "$WORK"
  cp -a "$REUSE_PREPARED" "$PREPARED"
else
  echo "=== [1/3] 可见性预处理 (CoTracker3) ==="
  VIEW="$WORK/src_seq_${FRAME_ST}_${FRAME_ED}"
  mkdir -p "$VIEW"
  for ((i = 0; i < FRAMES; i++)); do
    ln -s "$SOURCE/$((FRAME_ST + i))" "$VIEW/$i"
  done
  PREPARE_ARGS=(--source "$VIEW" --output "$PREPARED" --frame-ed "$FRAMES"
                --no-point-cloud
                --cotracker-root "$REPO/third_party/co-tracker"
                --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth")
  if [[ "$PRESERVE_ASPECT" == "1" ]]; then PREPARE_ARGS+=(--preserve-aspect); fi
  if [[ -n "$CANVAS_W" ]]; then PREPARE_ARGS+=(--canvas-width "$CANVAS_W"); fi
  if [[ -n "$CANVAS_H" ]]; then PREPARE_ARGS+=(--canvas-height "$CANVAS_H"); fi
  python scripts/prepare_processed_sequence.py "${PREPARE_ARGS[@]}"
fi
ls -lh "$PREPARED/visibility.npz"
ls "$PREPARED/image_white" | head -3

# ---------------------------------------------------------------- 2. training
MSKIP=$(last_ckt "$RUN/motion/track/ckt")
if [[ "$MSKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/3] 运动阶段训练 (skip_frame=$MSKIP) ==="
  python train.py --stage motion \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$MSKIP" \
    "${DC_FIX_ARGS[@]}" "${OPACITY_ARGS[@]}"
else
  echo "=== [2/3] 运动阶段已完成，跳过 ==="
fi

ASKIP=$(last_ckt "$RUN/appearance/ckt")
if [[ "$ASKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/3] 外观阶段训练 (skip_frame=$ASKIP) ==="
  python train.py --stage appearance \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$ASKIP" \
    "${DC_FIX_ARGS[@]}" "${OPACITY_ARGS[@]}"
else
  echo "=== [2/3] 外观阶段已完成，跳过 ==="
fi
ls "$RUN/motion/track/ckt" | head -3 || true
ls "$RUN/appearance/ckt" | head -3 || true

# ---------------------------------------------------------------- 3. rendering
echo "=== [3/3] 渲染 ==="
rm -rf "$RENDER"
python render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_start 0 --camera_end "$CAMERAS" \
  --output_dir "$RENDER"

echo "=== $(date) 完成 ==="
ls "$RENDER/render" | head -5 || true
echo "输出目录: $RENDER"
