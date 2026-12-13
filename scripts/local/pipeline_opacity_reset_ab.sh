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
#   CAMERAS          how many cameras to render, counted from 0
#                    (only used when RENDER_CAMERAS is not given)
#   RENDER_CAMERAS   the camera IDs to render, e.g. "2 3"     (default "2 3")
#   CANVAS_W/H       the prepared canvas                    (default: reuse only)
#   PRESERVE_ASPECT  "1" to letterbox the source            (required when preparing)
#   VISIBILITY_RESOLUTION
#                    "native" to track the source pixels and map the tracks
#                    into the canvas, "canvas" to track the canvas itself
#                    (default native, which is what the reference prepared
#                    sequence of this dataset was made with)
#   DC_FIX           margin,floor,all or off                (default all)
#   DC_MARGIN        the value of --first_frame_color_margin (default 0.01)
#   DC_FLOOR         the value of --dc_floor_projection      (default 0.01)
#   OPACITY_RESET    "1" to add --enable_opacity_reset      (default 0)
#   CHILD_COLOR_FROM_PARENT
#                    "1" to add --densify_child_color_parent (default 0)
#   INIT_COLOR_GRAY "1" to add --init_color_gray, which starts every EDGS
#                    seed from a neutral grey instead of the colour of the
#                    source pixel (default 0)
#   POINTS           how many points the model keeps.  Three ways to ask:
#                      (empty) or "auto"
#                          scale the 20000-point budget of the reference
#                          1920x1080 canvas with the content box of the
#                          prepared dataset (default)
#                      "base:N"
#                          the same, but from a budget of N points on the
#                          reference canvas
#                      "N"
#                          exactly N points, whatever the canvas is
#   REUSE_PREPARED   an existing prepared/ to copy          (default: prepare)
#   PREPARED_INPLACE "1" to read REUSE_PREPARED in place    (default 0)
#   TAOGS_PYTHON     an interpreter to use instead of activating the "taogs"
#                    conda environment (default: conda activate taogs)
#
# TAOGS_PYTHON exists for a second user who has no environment of their own:
# pointing it at a shared interpreter is enough, no clone of the conda
# environment is needed.  The default is unchanged.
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
CAMERAS_SET="${CAMERAS+x}"
CAMERAS="${CAMERAS:-4}"
CANVAS_W="${CANVAS_W:-}"
CANVAS_H="${CANVAS_H:-}"
PRESERVE_ASPECT_SET="${PRESERVE_ASPECT+x}"
PRESERVE_ASPECT="${PRESERVE_ASPECT:-0}"
# The resolution the visibility is tracked at.  "native" runs CoTracker on
# the untouched source pixels and maps the tracks into the canvas
# afterwards; "canvas" tracks the downscaled canvas instead.  The reference
# prepared sequence of this dataset -- and with it every arm of the A/B --
# was made with "native", so a run that prepares its own data has to use
# "native" too, or it trains on a different dataset than the arms it is
# compared against.
VISIBILITY_RESOLUTION="${VISIBILITY_RESOLUTION:-native}"
DC_FIX="${DC_FIX:-all}"
# The two margins can be set on their own, so that one of them can be swept
# without touching the other.  DC_FIX still decides which of them are on.
DC_MARGIN="${DC_MARGIN:-0.01}"
DC_FLOOR="${DC_FLOOR:-0.01}"
# The cameras the runs are compared on.  Rendering every camera of the
# sequence costs GPU time that nobody looks at, so the default is two:
# camera 2 and camera 3.  An explicit RENDER_CAMERAS wins over that; an
# explicit CAMERAS keeps the old behaviour of rendering the first N.
RENDER_CAMERAS="${RENDER_CAMERAS:-}"
if [[ -z "$RENDER_CAMERAS" ]]; then
  if [[ -n "$CAMERAS_SET" ]]; then
    RENDER_CAMERAS="$(seq -s' ' 0 $((CAMERAS - 1)))"
  else
    RENDER_CAMERAS="2 3"
  fi
fi
OPACITY_RESET="${OPACITY_RESET:-0}"
CHILD_COLOR_FROM_PARENT="${CHILD_COLOR_FROM_PARENT:-0}"
# The colour every EDGS seed starts from: the colour of the source pixel by
# default, a neutral grey with INIT_COLOR_GRAY=1.
INIT_COLOR_GRAY="${INIT_COLOR_GRAY:-0}"
# The number of points the model keeps.  Three ways to ask for one:
#   auto     the 20000-point budget of the reference 1920x1080 canvas, scaled
#            with the content box of the prepared dataset
#   base:N   the same, but from a budget of N points on the reference canvas
#   N        exactly N points, whatever the canvas is
# The number the automatic modes come to is worked out after the dataset has
# been prepared, because it depends on the canvas of the prepared dataset.
POINTS="${POINTS:-auto}"
POINTS_MODE="auto"
POINTS_VALUE=""
case "$POINTS" in
  auto)
    POINTS_MODE="auto"
    ;;
  base:*)
    POINTS_MODE="base"
    POINTS_VALUE="${POINTS#base:}"
    ;;
  *)
    POINTS_MODE="fixed"
    POINTS_VALUE="$POINTS"
    ;;
esac
if [[ "$POINTS_MODE" != "auto" ]]; then
  if ! [[ "$POINTS_VALUE" =~ ^[0-9]+$ ]] || [[ "$POINTS_VALUE" -lt 1 ]]; then
    echo "ERROR: POINTS=$POINTS is not a point count" >&2
    echo "       use a number (20000), base:N (base:20000) or auto" >&2
    exit 1
  fi
fi
REUSE_PREPARED="${REUSE_PREPARED:-}"
PREPARED_INPLACE="${PREPARED_INPLACE:-0}"

WORK="$REPO/output/$WORK_NAME"
PREPARED="$WORK/prepared"
RUN="$WORK/run"
RENDER="$WORK/render"

# The prepared sequence is read-only during training, so both arms of the A/B
# can read the same one instead of each copying it.  A prepared sequence of
# a hundred frames is several gigabytes, and a ten frame run uses a tenth of
# it, so the copy is mostly waste.
if [[ "$PREPARED_INPLACE" == "1" ]]; then
  if [[ -z "$REUSE_PREPARED" || ! -d "$REUSE_PREPARED/image_white" ]]; then
    echo "ERROR: PREPARED_INPLACE=1 needs REUSE_PREPARED to point at a prepared sequence" >&2
    exit 1
  fi
  PREPARED="$REUSE_PREPARED"
  echo "准备图就地复用: $PREPARED (训练期间只读)"
fi

set +u
if [[ -n "${TAOGS_PYTHON:-}" ]]; then
  # An interpreter was named explicitly; use it and skip the conda
  # environment, which the other user may not have.
  if [[ ! -x "$TAOGS_PYTHON" ]]; then
    echo "ERROR: TAOGS_PYTHON=$TAOGS_PYTHON is not an executable" >&2
    exit 1
  fi
  PYEXE="$TAOGS_PYTHON"
  echo "解释器: $PYEXE"
else
  source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
  conda activate taogs
  PYEXE="$(command -v python)"
fi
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
  *,all,*|*,margin,*) DC_FIX_ARGS+=(--first_frame_color_margin "$DC_MARGIN") ;;
esac
case ",$DC_FIX," in
  *,all,*|*,floor,*)  DC_FIX_ARGS+=(--dc_floor_projection "$DC_FLOOR") ;;
esac
OPACITY_ARGS=()
if [[ "$OPACITY_RESET" == "1" ]]; then
  OPACITY_ARGS+=(--enable_opacity_reset)
fi
CHILD_ARGS=()
if [[ "$CHILD_COLOR_FROM_PARENT" == "1" ]]; then
  CHILD_ARGS+=(--densify_child_color_parent)
fi
GRAY_ARGS=()
if [[ "$INIT_COLOR_GRAY" == "1" ]]; then
  GRAY_ARGS+=(--init_color_gray)
fi
# The point budget is resolved further down, once the prepared dataset is
# there: the automatic modes depend on the canvas of the prepared dataset,
# which does not exist yet.
POINT_ARGS=()
RESOLVED_POINTS=""
EXPECT_RESET="false"
if [[ "$OPACITY_RESET" == "1" ]]; then EXPECT_RESET="true"; fi
EXPECT_GRAY="false"
if [[ "$INIT_COLOR_GRAY" == "1" ]]; then EXPECT_GRAY="true"; fi

# ---------------------------------------------------------------- the arm check
# The two arms of the A/B must not share a run directory.  If they did, the
# second arm would find the first arm's checkpoints, treat them as its own
# and continue from them, and the result would be a model trained with the
# switch on and off at once, with nothing in the log to show it.
#
# Refusing to reuse a directory outright is not an option: the jobs run for
# hours and have to be resumable.  So the arm is checked instead.  The
# manifest records the switch, and train.py writes the manifest before the
# first checkpoint, so a directory with a manifest has a model and the
# directory can be compared; a directory without one holds no checkpoint yet
# and is safe to continue.
ARM_FILE="$WORK/ab_arm.txt"
HAVE_POINTS_RESOLVED=""
if [[ -f "$ARM_FILE" ]]; then
  HAVE_ARM="$(grep -m1 '^opacity_reset=' "$ARM_FILE" || true)"
  HAVE_FLOOR="$(grep -m1 '^dc_floor=' "$ARM_FILE" || true)"
  HAVE_GRAY="$(grep -m1 '^init_color_gray=' "$ARM_FILE" || true)"
  if [[ "$HAVE_ARM" != "opacity_reset=$EXPECT_RESET" ]]; then
    echo "ERROR: $WORK was started as [$HAVE_ARM] but this run is [opacity_reset=$EXPECT_RESET]" >&2
    echo "       the two arms of the A/B must use different WORK_NAME values" >&2
    exit 1
  fi
  # The margin is part of the arm as well: a run that was started with one
  # value must not be continued with another, or the two halves of the model
  # were trained differently.
  if [[ -n "$HAVE_FLOOR" && "$HAVE_FLOOR" != "dc_floor=$DC_FLOOR" ]]; then
    echo "ERROR: $WORK was started with [$HAVE_FLOOR] but this run uses [dc_floor=$DC_FLOOR]" >&2
    echo "       a run must not be continued with a different DC floor" >&2
    exit 1
  fi
  # The colour the seeds start from is part of the arm too: a run started
  # with the source pixel colour and one continued with a grey start would
  # be two different models in the same directory.
  if [[ -n "$HAVE_GRAY" && "$HAVE_GRAY" != "init_color_gray=$EXPECT_GRAY" ]]; then
    echo "ERROR: $WORK was started with [$HAVE_GRAY] but this run uses [init_color_gray=$EXPECT_GRAY]" >&2
    echo "       a run must not be continued with a different seed colour" >&2
    exit 1
  fi
  # The number of points is part of the arm too: a run started with one
  # budget and continued with another is two different models.
  HAVE_POINTS="$(grep -m1 '^points=' "$ARM_FILE" || true)"
  if [[ -n "$HAVE_POINTS" && "$HAVE_POINTS" != "points=$POINTS" ]]; then
    echo "ERROR: $WORK was started with [$HAVE_POINTS] but this run uses [points=$POINTS]" >&2
    echo "       a run must not be continued with a different point budget" >&2
    exit 1
  fi
  # The budget the automatic modes came to is kept as well.  It is compared
  # once the dataset is prepared and the number is worked out again, because
  # that is the first moment the number is known.
  HAVE_POINTS_RESOLVED="$(grep -m1 '^points_resolved=' "$ARM_FILE" || true)"
  echo "resume: $WORK was started as [$HAVE_ARM ${HAVE_FLOOR} ${HAVE_GRAY} ${HAVE_POINTS}]"
fi
if [[ -f "$RUN/run_manifest.json" ]]; then
  HAVE_RESET="$("$PYEXE" - "$RUN/run_manifest.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(str(d.get("cli_args", {}).get("enable_opacity_reset", "missing")).lower())
except Exception:
    print("unreadable")
PY
)"
  if [[ "$HAVE_RESET" != "$EXPECT_RESET" ]]; then
    echo "ERROR: $RUN was produced with --enable_opacity_reset=$HAVE_RESET," \
         "this run uses $EXPECT_RESET" >&2
    echo "       the two arms of the A/B must use different WORK_NAME values" >&2
    exit 1
  fi
  echo "resume: $RUN carries enable_opacity_reset=$HAVE_RESET"
fi
mkdir -p "$WORK"
echo "opacity_reset=$EXPECT_RESET" > "$ARM_FILE"
echo "dc_floor=$DC_FLOOR" >> "$ARM_FILE"
echo "init_color_gray=$EXPECT_GRAY" >> "$ARM_FILE"
echo "points=$POINTS" >> "$ARM_FILE"
echo "points_mode=$POINTS_MODE" >> "$ARM_FILE"

# Two jobs writing the same run directory would interleave their
# checkpoints and produce a model that is neither arm.  The arm check
# above catches the case where the two jobs disagree about the switch,
# but not the case where they agree.  The lock catches it: the kernel
# releases it when the job ends, so a resumed run can always take it
# again, and a second job standing by finds it held and stops.
exec 9>"$WORK/.lock"
if ! flock -n 9; then
  echo "ERROR: another job is already writing $WORK" >&2
  echo "       wait for it to finish, or use a different WORK_NAME" >&2
  exit 1
fi

echo "=== $(date) job=${SLURM_JOB_ID:-local} node=$(hostname) ==="
# A diagnostic, not a gate: a node without nvidia-smi on the PATH should not
# abort a twelve hour run.
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv || echo "WARNING: nvidia-smi unavailable on this node"
echo "source=$SOURCE frames=[$FRAME_ST,$FRAME_ED) render_cameras=[$RENDER_CAMERAS] work=$WORK_NAME"
echo "DC_FIX=$DC_FIX -> ${DC_FIX_ARGS[*]:-(none)}"
echo "OPACITY_RESET=$OPACITY_RESET -> ${OPACITY_ARGS[*]:-(none)}"
echo "CHILD_COLOR_FROM_PARENT=$CHILD_COLOR_FROM_PARENT -> ${CHILD_ARGS[*]:-(none)}"
echo "INIT_COLOR_GRAY=$INIT_COLOR_GRAY -> ${GRAY_ARGS[*]:-(none)}"
echo "POINTS=$POINTS (mode=$POINTS_MODE)"
echo "VISIBILITY_RESOLUTION=$VISIBILITY_RESOLUTION"

# ---------------------------------------------------------------- 1. preprocess
# The preparation writes the visibility last, so a prepared sequence is
# complete exactly when visibility.npz is there.  image_white alone is also
# there after a preparation that was interrupted half way, and skipping the
# preparation then would leave the run without the flow it trains on.
if [[ -f "$PREPARED/visibility.npz" ]]; then
  # A resumed run: the prepared sequence is complete.  Running the
  # preparation again would fail on the differing preprocessing metadata.
  echo "=== [1/3] 准备图已存在, 跳过预处理 ==="
elif [[ -n "$REUSE_PREPARED" && -f "$REUSE_PREPARED/visibility.npz" ]]; then
  echo "=== [1/3] 复用已验证的准备图 $REUSE_PREPARED ==="
  mkdir -p "$PREPARED"
  # Copy the contents, not the directory: `cp -a src dst` puts the source
  # *inside* dst when dst already exists, which happens when a previous run
  # was interrupted before it wrote image_white.
  cp -a "$REUSE_PREPARED/." "$PREPARED/"
else
  echo "=== [1/3] 可见性预处理 (CoTracker3) ==="
  # The point budget is scaled with the content box the dataset is prepared
  # with, and --preserve-aspect decides that box: on the 2048x1500 canvas
  # the letterboxed content is 1475x1080 (38569 points) while the stretched
  # one is 1920x1080 (29630 points), 23% fewer.  A silent default would
  # therefore change the size of the model, so it has to be said out loud.
  if [[ -z "$PRESERVE_ASPECT_SET" ]]; then
    echo "ERROR: PRESERVE_ASPECT is not set and no prepared sequence is reused." >&2
    echo "       It changes the content box and with it the point budget" >&2
    echo "       (2048x1500: 1 -> 38569 points, 0 -> 29630 points)." >&2
    echo "       Set PRESERVE_ASPECT=1 or 0 explicitly, or point" >&2
    echo "       REUSE_PREPARED at a prepared sequence." >&2
    exit 1
  fi
  VIEW="$WORK/src_seq_${FRAME_ST}_${FRAME_ED}"
  mkdir -p "$VIEW"
  for ((i = 0; i < FRAMES; i++)); do
    # -f: a resumed run finds the links of the interrupted attempt and has
    # to be able to replace them.
    ln -sfn "$SOURCE/$((FRAME_ST + i))" "$VIEW/$i"
  done
  # The camera calibration lives next to the frames in the source, not in
  # the view, so the view has to carry it: the preparation reads the poses
  # from source/transforms.json and the images from source/<frame>/.
  for calibration in transforms.json colmap; do
    if [[ -e "$SOURCE/$calibration" ]]; then
      ln -sfn "$SOURCE/$calibration" "$VIEW/$calibration"
    fi
  done
  PREPARE_ARGS=(--source "$VIEW" --output "$PREPARED" --frame-ed "$FRAMES"
                --no-point-cloud
                --visibility-resolution "$VISIBILITY_RESOLUTION"
                --cotracker-root "$REPO/third_party/co-tracker"
                --checkpoint "$REPO/third_party/co-tracker/checkpoints/scaled_offline.pth")
  if [[ "$PRESERVE_ASPECT" == "1" ]]; then PREPARE_ARGS+=(--preserve-aspect); fi
  if [[ -n "$CANVAS_W" ]]; then PREPARE_ARGS+=(--canvas-width "$CANVAS_W"); fi
  if [[ -n "$CANVAS_H" ]]; then PREPARE_ARGS+=(--canvas-height "$CANVAS_H"); fi
  # The preparation keeps the cameras whose visibility is already there and
  # only computes the missing ones, so an interrupted preparation is
  # resumed rather than restarted.
  "$PYEXE" scripts/prepare_processed_sequence.py "${PREPARE_ARGS[@]}"
fi
ls -lh "$PREPARED/visibility.npz"
ls "$PREPARED/image_white" | head -3

# ---------------------------------------------------------------- the budget
# The point budget buys pixels, not points, so the number of points a run
# needs depends on how much subject its canvas shows: the 2048x1500 canvas
# of this dataset shows 1.93x more subject area than the letterboxed
# 1920x1080 canvas the base budget was measured on.  The automatic modes
# therefore scale the budget with the content box of the prepared dataset,
# which is why they can only be worked out now that the dataset is there.
#
# train.py works the same number out for itself, through the same function,
# so the number below is the number the training runs with.
if [[ "$POINTS_MODE" == "fixed" ]]; then
  RESOLVED_POINTS="$POINTS_VALUE"
  # The EDGS seeds are FPS-sampled to that count and the motion stage
  # converges to it, so the model keeps the same number of points whatever
  # the canvas is.
  POINT_ARGS+=(--edgs_fps_target_points "$RESOLVED_POINTS"
               --densify_target_points "$RESOLVED_POINTS")
  echo "point budget: fixed at $RESOLVED_POINTS points"
else
  RESOLVE_ARGS=()
  if [[ "$POINTS_MODE" == "base" ]]; then RESOLVE_ARGS+=(--base "$POINTS_VALUE"); fi
  RESOLVED_POINTS="$("$PYEXE" scripts/local/resolve_point_budget.py "$PREPARED" \
                     "${RESOLVE_ARGS[@]}" --explain)"
  if [[ "$POINTS_MODE" == "base" ]]; then
    # The base of the scaling is handed to train.py instead of the scaled
    # number, so that the training keeps its own automatic behaviour: it
    # still knows the budget came from a canvas and not from a count.
    POINT_ARGS+=(--point_budget_base "$POINTS_VALUE")
  fi
  echo "point budget: $RESOLVED_POINTS points (${POINTS_MODE})"
fi

# A run that was started with one budget must not be continued with
# another, and the number the automatic modes come to depends on the canvas
# of the prepared dataset, so it is compared as well.
if [[ -n "$HAVE_POINTS_RESOLVED" && "$HAVE_POINTS_RESOLVED" != "points_resolved=$RESOLVED_POINTS" ]]; then
  echo "ERROR: $WORK was started with [$HAVE_POINTS_RESOLVED] but this run works out [$RESOLVED_POINTS]" >&2
  echo "       a run must not be continued with a different point budget" >&2
  exit 1
fi
echo "points_resolved=$RESOLVED_POINTS" >> "$ARM_FILE"

# ---------------------------------------------------------------- 2. training
MSKIP=$(last_ckt "$RUN/motion/track/ckt")
if [[ "$MSKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/3] 运动阶段训练 (skip_frame=$MSKIP) ==="
  "$PYEXE" train.py --stage motion \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$MSKIP" \
    "${DC_FIX_ARGS[@]}" "${OPACITY_ARGS[@]}" "${CHILD_ARGS[@]}" "${GRAY_ARGS[@]}" "${POINT_ARGS[@]}"
else
  echo "=== [2/3] 运动阶段已完成，跳过 ==="
fi

ASKIP=$(last_ckt "$RUN/appearance/ckt")
if [[ "$ASKIP" -lt $((FRAMES - 1)) ]]; then
  echo "=== [2/3] 外观阶段训练 (skip_frame=$ASKIP) ==="
  "$PYEXE" train.py --stage appearance \
    -s "$PREPARED/image_white" -m "$RUN" \
    --frame_st 0 --frame_ed "$FRAMES" \
    --flow_path "$PREPARED/visibility.npz" \
    --parallel_load --skip_frame "$ASKIP" \
    "${DC_FIX_ARGS[@]}" "${OPACITY_ARGS[@]}" "${CHILD_ARGS[@]}" "${GRAY_ARGS[@]}" "${POINT_ARGS[@]}"
else
  echo "=== [2/3] 外观阶段已完成，跳过 ==="
fi
ls "$RUN/motion/track/ckt" | head -3 || true
ls "$RUN/appearance/ckt" | head -3 || true

# The budget the training used is written into the manifest, so the number
# the pipeline worked out can be checked against the number the model was
# actually trained with.  A disagreement means the pipeline and train.py
# disagree about the canvas, which would make the run hard to read.
if [[ -f "$RUN/run_manifest.json" ]]; then
  MANIFEST_POINTS="$("$PYEXE" - "$RUN/run_manifest.json" <<'PY'
import json, sys
try:
    budget = json.load(open(sys.argv[1])).get("point_budget") or {}
    print(budget.get("densify_target_points", "missing"))
except Exception:
    print("unreadable")
PY
)"
  if [[ "$MANIFEST_POINTS" != "$RESOLVED_POINTS" ]]; then
    echo "WARNING: the pipeline worked out $RESOLVED_POINTS points, the manifest says $MANIFEST_POINTS" >&2
  else
    echo "point budget: the manifest agrees, $MANIFEST_POINTS points"
  fi
fi

# ---------------------------------------------------------------- 3. rendering
echo "=== [3/3] 渲染 ==="
rm -rf "$RENDER"
"$PYEXE" render.py -m "$RUN" --stage appearance \
  --frame_st 0 --frame_ed "$FRAMES" \
  --camera_ids $RENDER_CAMERAS \
  --output_dir "$RENDER"

# ---------------------------------------------------------------- 4. video
# The video of a run belongs next to the frames it was made of, so it is
# written into the render directory itself.  One video per rendered camera.
echo "=== [4/4] 视频 ==="
for cam in $RENDER_CAMERAS; do
  "$PYEXE" scripts/local/make_preview.py --render-dir "$RENDER/render" --out "$RENDER" \
    --video-frames 0 "$FRAMES" --video-camera "$cam" --fps 10 2>&1 | grep -a "^video:" || true
done
ls "$RENDER"/*.mp4 2>/dev/null || true

echo "=== $(date) 完成 ==="
ls "$RENDER/render" | head -5 || true
echo "输出目录: $RENDER"
