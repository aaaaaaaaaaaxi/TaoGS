#!/usr/bin/env python3
"""Inspect a prepared TaoGS subject directory and report its shape.

Reports the calibrated cameras, the video that recorded each of them and the
frame count of every video, so a clip length can be chosen before the
expensive stages run.

Usage:
    python inspect_subject.py --seq <dir>
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    seq = args.seq

    videos = sorted(seq.glob("data*.mp4"),
                    key=lambda p: int(p.stem[4:]))
    print(f"videos: {len(videos)}")
    ids = [int(p.stem[4:]) for p in videos]
    if ids:
        print(f"video ids: min={min(ids)} max={max(ids)} "
              f"missing={sorted(set(range(min(ids), max(ids) + 1)) - set(ids))}")

    bg = sorted(seq.glob("bg/*.png"),
                key=lambda p: int(p.stem))
    print(f"bg plates: {len(bg)}")
    if bg:
        bids = [int(p.stem) for p in bg]
        print(f"bg ids: min={min(bids)} max={max(bids)} "
              f"missing={sorted(set(range(min(bids), max(bids) + 1)) - set(bids))}")

    for sub in ("colmap/sparse/0", "sparse/0"):
        d = seq / sub
        print(f"{sub}: {'present' if d.is_dir() else 'MISSING'}"
              + (f" -> {sorted(p.name for p in d.iterdir())}" if d.is_dir() else ""))

    # Frame counts: read every video's container header.  A full decode would
    # cost minutes and the container count is what the extractor uses.
    counts = Counter()
    per_video = {}
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        per_video[video.name] = dict(frames=n, fps=fps, width=w, height=h)
        counts[n] += 1
    print(f"frame-count histogram: {dict(counts)}")
    if per_video:
        first = next(iter(per_video.values()))
        print(f"resolution: {first['width']}x{first['height']}  fps: {first['fps']}")
        print(f"min frames: {min(v['frames'] for v in per_video.values())}  "
              f"max frames: {max(v['frames'] for v in per_video.values())}")

    # Calibrated cameras and the video that recorded each of them.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import magic2_common as cfg
    mapping = cfg.calibrated_cameras()
    names = cfg.camera_names()
    print(f"calibrated cameras: {len(names)}")
    missing_video = []
    for name in names:
        stem = int(Path(name).stem)
        if not (seq / f"data{stem + 1}.mp4").exists():
            missing_video.append(name)
    print(f"calibrated cameras without a video: {missing_video}")
    ids = sorted(int(Path(n).stem) for n in names)
    print(f"camera ids: min={ids[0]} max={ids[-1]} "
          f"gaps={sorted(set(range(ids[0], ids[-1] + 1)) - set(ids))}")

    if args.json_out:
        args.json_out.write_text(json.dumps(
            dict(videos=per_video, calibrated=list(names),
                 missing_video=missing_video), indent=2))
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
