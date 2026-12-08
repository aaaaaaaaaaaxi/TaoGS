#!/bin/bash
# Driver: wait for the Change_Clothes download, then run the preprocessing
# chain (unzip -> extract -> matte -> undistort) and build the camera sheet.
#
# Every stage is submitted with sbatch; the stages are chained with
# --dependency=afterok so a failure stops the chain.
#
# The final training/render stage is NOT submitted here: the camera range
# depends on which camera turned out to be the frontal one, which is decided
# from the sheet this driver produces.
set -uo pipefail

REPO=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
LOCAL="$REPO/scripts/local"
SEQ=/hpc2hdd/home/ntang745/workspace/HiFiHuman/TaoGS_Dataset/TaoGS_Dataset/4K_Actor2_Change_Clothes_1
LOG=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/logs
mkdir -p "$LOG"

say() { echo "[driver $(date +%T)] $*"; }

# ---------------------------------------------------------------- 1. download
say "waiting for the download to finish"
# The part sizes are fixed by the upstream `split` command (1 GiB each, the
# last one holds the remainder).  Waiting for the exact sizes is stronger than
# waiting for the file count: a partially written part has the right name.
while true; do
  ok=1; n=0
  while read -r pname psize; do
    f="$SEQ/4K_Actor2_Change_Clothes_1.zip.$pname"
    if [ -f "$f" ] && [ "$(stat -c %s "$f" 2>/dev/null)" = "$psize" ]; then
      n=$((n + 1))
    else
      ok=0
    fi
  done <<'PARTS'
partaa 1073741824
partab 1073741824
partac 1073741824
partad 1073741824
partae 1073741824
partaf 988162629
PARTS
  # pgrep is unusable on this image (it fails with "cannot allocate ..."), so
  # the downloader is looked up through ps.
  running=$(ps -eo cmd | grep -c "[h]f_dl2.sh")
  # A part that is still being assembled leaves its chunk directory behind.
  leftover=$(find "$SEQ" -maxdepth 1 -name "*.chunks" -type d | wc -l)
  say "parts_complete=$n/6  dl_running=$running  chunkdirs=$leftover  size=$(du -sh "$SEQ" 2>/dev/null | cut -f1)"
  if [ "$ok" -eq 1 ] && [ "$leftover" -eq 0 ]; then break; fi
  sleep 30
done
say "download complete"

# The hf CLI leaves a .cache directory next to the files; drop it so the
# subject folder matches the 4K_Actor1_Magic_2 layout.
rm -rf /hpc2hdd/home/ntang745/workspace/HiFiHuman/TaoGS_Dataset/.cache

# ---------------------------------------------------------------- 2. unzip
if [ -d "$SEQ/colmap/sparse/0" ] && [ -d "$SEQ/sparse/0" ]; then
  say "already extracted, skipping the unzip job"
  J_UNZIP=""
else
  say "submitting the unzip job"
  J_UNZIP=$(cd "$REPO" && sbatch --parsable "$LOCAL/prep_cc_unzip.sh")
  say "unzip job $J_UNZIP"

  say "waiting for the unzip job $J_UNZIP"
  while squeue -h -j "$J_UNZIP" | grep -q .; do sleep 20; done
  if ! sacct -j "$J_UNZIP" -n -X | grep -q COMPLETED; then
    say "FATAL: unzip job did not complete"; exit 1
  fi
  say "unzip done"
fi

# The Change_Clothes archive stores its payload under a top-level prefix
# directory, so the extraction lands one level deeper than the Magic_2 layout.
INNER="$SEQ/4K_Actor2_Change_Clothes_1"
if [ -d "$INNER" ] && [ ! -d "$SEQ/colmap/sparse/0" ]; then
  say "lifting the payload out of $INNER"
  shopt -s dotglob
  mv "$INNER"/* "$SEQ"/
  shopt -u dotglob
  rmdir "$INNER" || true
fi

# ---------------------------------------------------------------- 3. inspect
say "running the subject inspection"
WORK="$REPO/output/taogs_change_clothes"
mkdir -p "$WORK"
# The cluster's conda base ships gcc activation scripts whose compiler backend
# was stripped from the image, so they dereference unset variables
# (CONDA_BACKUP_HOST, _CONDA_PYTHON_SYSCONFIGDATA_NAME_USED, ...).  Under
# `set -u` that aborts the job, so relax it just around the activation.
set +u
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate taogs
set -u
cd "$REPO"
python "$LOCAL/inspect_subject.py" --seq "$SEQ" \
  --json-out "$WORK/subject_info.json" \
  > "$WORK/subject_info.txt" 2>&1
cat "$WORK/subject_info.txt"

# The clip length is the shortest video: a video that is short would leave
# holes in the frame range, and the extractor stops at the shortest one anyway.
FRAMES=$(python - <<'PY'
import json
info = json.load(open("/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/taogs_change_clothes/subject_info.json"))
counts = [v["frames"] for v in info["videos"].values()]
print(min(counts) if counts else 0)
PY
)
say "clip length = $FRAMES frames"
if [ "$FRAMES" -le 0 ]; then say "FATAL: no frames found"; exit 1; fi
echo "$FRAMES" > "$WORK/frames.txt"

# ---------------------------------------------------------------- 4. preprocess
say "submitting extract -> matte -> undistort"
J_EXTRACT=$(cd "$REPO" && FRAMES="$FRAMES" sbatch --parsable "$LOCAL/prep_cc_extract.sh")
say "extract job $J_EXTRACT"
J_MATTE=$(cd "$REPO" && FRAMES="$FRAMES" sbatch --parsable --dependency=afterok:$J_EXTRACT "$LOCAL/prep_cc_matte.sh")
say "matte job $J_MATTE"
J_UNDIST=$(cd "$REPO" && FRAMES="$FRAMES" sbatch --parsable --dependency=afterok:$J_MATTE "$LOCAL/prep_cc_undistort.sh")
say "undistort job $J_UNDIST"

# ---------------------------------------------------------------- 5. camera sheet
say "waiting for the undistort job $J_UNDIST"
while squeue -h -j "$J_UNDIST" | grep -q .; do sleep 30; done
if sacct -j "$J_UNDIST" -n -X | grep -q COMPLETED; then
  say "undistort done; building the camera sheet"
  python "$LOCAL/pick_front_cam.py" \
    --source "$REPO/output/taogs_change_clothes/source" --frame 0 \
    --out "$REPO/output/taogs_change_clothes/camera_sheet_frame0.png"
  say "sheet: $REPO/output/taogs_change_clothes/camera_sheet_frame0.png"
else
  say "FATAL: undistort job failed"
fi

say "PREPROCESS CHAIN COMPLETE -- ready for the training job"
