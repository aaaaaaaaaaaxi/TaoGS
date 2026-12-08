#!/usr/bin/env python
"""Extract the 4K frames of every calibrated camera.

One worker per camera decodes its video sequentially, so every frame is
decoded exactly once instead of seeking per frame.  Frames already on disk are
skipped, which makes the stage restartable.
"""
import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import magic2_common as cfg

PNG_ARGS = [cv2.IMWRITE_PNG_COMPRESSION, 1]


def extract_one(job):
    camera_name, max_frames = job
    source = cfg.camera_video(camera_name)
    if not source.exists():
        return camera_name, 0, 0, f"missing {source.name}"
    camera_id = int(Path(camera_name).stem)
    target_dir = cfg.RAW
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        return camera_name, 0, 0, f"cannot open {source.name}"
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames)
    written = skipped = 0
    index = 0
    try:
        while index < total:
            ok, frame = cap.read()
            if not ok:
                break
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / str(index) / f"{camera_id}.png"
            if target.exists():
                skipped += 1
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(target), frame, PNG_ARGS):
                    return camera_name, written, skipped, f"write failed {target}"
                written += 1
            index += 1
    finally:
        cap.release()
    return camera_name, written, skipped, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--frames", type=int, default=cfg.TOTAL_FRAMES)
    args = parser.parse_args()

    names = cfg.camera_names()
    print(f"extracting {len(names)} cameras -> {cfg.RAW}", flush=True)
    failed = []
    with mp.Pool(args.workers) as pool:
        for name, written, skipped, error in pool.imap_unordered(
                extract_one, [(n, args.frames) for n in names]):
            status = f"ok wrote={written} skipped={skipped}"
            if error:
                status = f"FAIL {error}"
                failed.append(name)
            print(f"  camera {name}: {status}", flush=True)
    if failed:
        raise SystemExit(f"extraction failed for {failed}")
    print("extraction done", flush=True)


if __name__ == "__main__":
    main()
