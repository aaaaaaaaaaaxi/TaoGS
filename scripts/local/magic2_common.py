"""Shared configuration for the TaoGS dataset preparation.

The dataset ships as one multi-view video per camera (data<camera+1>.mp4) plus
one background plate per camera and a COLMAP calibration.  Only the cameras
that carry calibration are used downstream; the camera_ids follow COLMAP's
lexicographic scan order, so the mapping is read from images.bin.

Several subjects of the HiFiHuman TaoGS dataset are prepared with the same
three stages (extract -> matte -> undistort).  The subject is selected with
the TAOGS_SUBJECT environment variable; the default keeps the original
4K_Actor1_Magic_2 run reproducible.

Layout produced here (all paths are absolute, independent of the CWD):

    <repo>/output/<work name>/
        raw/<frame>/<camera>.png      extracted frames (scratch, deleted)
        com/<frame>/<camera>.png      matted RGBA frames (scratch, deleted)
        source/<frame>/<camera>.png   undistorted RGBA frames (kept)
        source/transforms.json        NGP-style calibration
        source/points3d.ply           first-frame point cloud
"""
import importlib.util
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Subject -> work directory name and clip length.  TAOGS_FRAMES overrides the
# clip length for a subject whose length is not known in advance.
SUBJECT_WORK = {
    "4K_Actor1_Magic_2": "taogs_magic2",
    "4K_Actor2_Change_Clothes_1": "taogs_change_clothes",
}
SUBJECT_FRAMES = {
    "4K_Actor1_Magic_2": 234,
    "4K_Actor2_Change_Clothes_1": 329,
}
SUBJECT = os.environ.get("TAOGS_SUBJECT", "4K_Actor1_Magic_2")
if SUBJECT not in SUBJECT_WORK:
    raise SystemExit(f"unknown TAOGS_SUBJECT={SUBJECT!r}; "
                     f"known subjects: {sorted(SUBJECT_WORK)}")

WORK = REPO / "output" / SUBJECT_WORK[SUBJECT]
RAW = WORK / "raw"
COM = WORK / "com"
SRC = WORK / "source"

DATASET_ROOT = Path("/hpc2hdd/home/ntang745/workspace/HiFiHuman/TaoGS_Dataset/TaoGS_Dataset")
SEQ = DATASET_ROOT / SUBJECT
BG = SEQ / "bg"
FIRST_FRAME_PCD = (DATASET_ROOT / "first_frame_pcds" / "first_frame_pcds"
                   / f"{SUBJECT}.ply")
BMV2 = Path("/hpc2hdd/home/ntang745/workspace/HiFiHuman/BackgroundMattingV2")
BMV2_CKPT = BMV2 / "ckpt" / "pytorch_resnet50.pth"

COLMAP_LOADER = REPO / "scene" / "colmap_loader.py"

# Every camera is synchronised; TAOGS_FRAMES overrides the per-subject length.
TOTAL_FRAMES = int(os.environ.get("TAOGS_FRAMES") or SUBJECT_FRAMES[SUBJECT])


def colmap_module():
    """Load the repository's COLMAP reader without importing the CUDA scene."""
    spec = importlib.util.spec_from_file_location("magic2_colmap_loader", COLMAP_LOADER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibrated_cameras():
    """Return (name -> camera_id) for every camera with calibration.

    The COLMAP image names are the camera indices ("0.png" .. "80.png") but the
    camera_ids follow COLMAP's lexicographic scan order, so the mapping has to
    be read from images.bin rather than assumed.
    """
    colmap = colmap_module()
    images = colmap.read_extrinsics_binary(str(SEQ / "colmap" / "sparse" / "0" / "images.bin"))
    mapping = {}
    for image in images.values():
        name = Path(image.name).name
        mapping[name] = image.camera_id
    return mapping


def camera_names():
    """Calibrated camera file names, ordered by numeric camera index."""
    return sorted(calibrated_cameras(), key=lambda n: int(Path(n).stem))


def camera_video(camera_name):
    """Video file that recorded a camera index."""
    return SEQ / f"data{int(Path(camera_name).stem) + 1}.mp4"


def png_is_complete(path):
    """True when the file is a PNG that ends with a well-formed IEND chunk.

    A job killed mid-write leaves a truncated PNG behind.  Such a file still
    exists, so an existence-based resume would happily reuse it, and some
    decoders return a partially decoded image instead of failing.  Checking the
    trailing IEND chunk is cheap and catches every truncation.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(-12, os.SEEK_END)
            tail = handle.read(12)
    except OSError:
        return False
    return len(tail) == 12 and tail[4:8] == b"IEND"
