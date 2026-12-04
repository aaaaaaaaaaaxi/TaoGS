#!/usr/bin/env python3
"""Build a pure-white-background copy of a lilang frame range.

The delivered sequence stores transparent pixels as black RGB (alpha == 0).
This script composites every frame onto an opaque white background and writes
plain 3-channel RGB PNGs, so the alpha channel is gone and the background is
exactly (255, 255, 255).

Frame range convention is LEFT-CLOSED and RIGHT-OPEN: ``--frame-st 870
--frame-ed 880`` copies source frames 870..879 (10 frames).  The output uses
*relative* frame indices 0..N-1, because that is what the TaoGS loader
addresses (``readCamerasFromTransforms`` joins ``<source>/<load_frame_id>/``).

``transforms.json`` and ``points3d.ply`` are copied verbatim so the result is a
drop-in replacement for the original sequence directory.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


def composite_over_white(bgr, alpha):
    """Alpha-composite straight-alpha BGR over an opaque white background."""
    weight = alpha.astype(np.float32) / 255.0
    blended = bgr.astype(np.float32) * weight[..., None] + 255.0 * (1.0 - weight[..., None])
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True,
                        help='original sequence directory (RGBA frames)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frame-st', type=int, required=True)
    parser.add_argument('--frame-ed', type=int, required=True,
                        help='exclusive end frame')
    args = parser.parse_args()

    if args.frame_ed - args.frame_st < 2:
        raise ValueError('need at least two frames')

    transforms = json.loads((args.source / 'transforms.json').read_text())
    cameras = sorted(int(Path(frame['file_path']).stem)
                     for frame in transforms['frames'])
    expected = (transforms['frames'][0]['w'], transforms['frames'][0]['h'])
    print('source=%s' % args.source)
    print('cameras=%d  calibration size=%s' % (len(cameras), expected))
    print('frames %d..%d (left-closed, right-open) -> %d frames'
          % (args.frame_st, args.frame_ed - 1, args.frame_ed - args.frame_st))

    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source / 'transforms.json', args.output / 'transforms.json')
    if (args.source / 'points3d.ply').exists():
        shutil.copy2(args.source / 'points3d.ply', args.output / 'points3d.ply')
    else:
        raise FileNotFoundError(args.source / 'points3d.ply')

    for relative in range(args.frame_ed - args.frame_st):
        absolute = args.frame_st + relative
        target_dir = args.output / str(relative)
        target_dir.mkdir(parents=True, exist_ok=True)
        for camera in cameras:
            name = '%02d.png' % camera
            source_png = args.source / str(absolute) / name
            raw = cv2.imread(str(source_png), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise FileNotFoundError(source_png)
            if raw.shape[:2] != (expected[1], expected[0]):
                raise ValueError('size mismatch %s: %s' % (source_png, raw.shape))
            if raw.ndim == 3 and raw.shape[2] == 4:
                rgb = composite_over_white(raw[:, :, :3], raw[:, :, 3])
            elif raw.ndim == 3 and raw.shape[2] == 3:
                rgb = raw
            else:
                raise ValueError('unexpected shape %s: %s' % (source_png, raw.shape))
            if not cv2.imwrite(str(target_dir / name), rgb,
                               [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError('could not write %s' % (target_dir / name))
        print('  frame %d -> %s  (%d cameras)' % (absolute, target_dir, len(cameras)),
              flush=True)

    # ---------------------------------------------------------------- verify
    problems = []
    for relative in range(args.frame_ed - args.frame_st):
        target_dir = args.output / str(relative)
        names = sorted(os.listdir(target_dir))
        if len(names) != len(cameras):
            problems.append('%s has %d files' % (target_dir, len(names)))
            continue
        for name in names:
            path = target_dir / name
            probe = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if probe is None or probe.ndim != 3 or probe.shape[2] != 3:
                problems.append('%s is not a 3-channel image' % path)
                break
            if probe.shape[:2] != (expected[1], expected[0]):
                problems.append('%s has size %s' % (path, probe.shape[:2]))
                break
            corner = probe[0, 0]
            if not (corner == 255).all():
                problems.append('%s corner is %s, not pure white' % (path, corner))
                break
    if problems:
        print('VERIFY FAILED:')
        for problem in problems[:20]:
            print('   ', problem)
        sys.exit(1)
    print('VERIFY OK: %d frames x %d cameras, 3-channel RGB, %dx%d, pure white corner'
          % (args.frame_ed - args.frame_st, len(cameras), expected[0], expected[1]))


if __name__ == '__main__':
    main()
