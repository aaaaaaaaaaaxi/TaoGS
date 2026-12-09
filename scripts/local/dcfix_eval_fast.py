#!/usr/bin/env python3
"""Parallel version of dcfix_eval.py.

The metrics are not re-implemented: the magenta criterion, the PSNR and the
loader come from dcfix_eval itself, so every number this script prints is the
number dcfix_eval.py prints.  Only the loop over the frame/camera pairs is
parallel, which turns a twelve minute comparison of two ten-frame runs into
well under a minute.

Usage:
  python dcfix_eval_fast.py --run "LABEL=RENDER_DIR" [--run ...]
  python dcfix_eval_fast.py --per-frame --per-camera --run ...
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcfix_eval import load, magenta_mask, parse_run, psnr  # noqa: E402

PAIRS_PER_JOB = 8


def evaluate_chunk(task):
    """Evaluate a chunk of (frame, camera) pairs of one render directory."""
    render_dir, left, right, triples = task
    out = []
    for frame, camera in triples:
        gp = os.path.join(render_dir, "gt", "%d_%d.png" % (frame, camera))
        rp = os.path.join(render_dir, "render", "%d_%d.png" % (frame, camera))
        if not (os.path.exists(gp) and os.path.exists(rp)):
            out.append((frame, camera, None, 1))
            continue
        g, r = load(gp), load(rp)
        h, w = g.shape[:2]
        cmask = np.zeros((h, w), bool)
        cmask[:, left or 0:right or w] = True
        fmask = g.min(axis=2) < 250
        if not cmask.any() or not fmask.any():
            out.append((frame, camera, None, 2))
            continue
        out.append((frame, camera, (
            psnr(g, r),
            psnr(g, r, cmask),
            psnr(g, r, fmask),
            int(magenta_mask(r).sum()),
            fmask.sum() / fmask.size * 100,
            w,
            h,
        ), 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR[LEFT:RIGHT]")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=32)
    ap.add_argument("--camera-ids", type=int, nargs="+", default=None,
                    help="explicit camera IDs to evaluate (overrides --cameras)")
    ap.add_argument("--per-frame", action="store_true")
    ap.add_argument("--per-camera", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    header = "%-22s %9s %8s %8s %8s %10s %8s" % (
        "run", "canvas", "full", "content", "fg", "magenta", "mag%")
    print(header)
    print("-" * len(header))

    for spec in args.run:
        label, render_dir, left, right = parse_run(spec)
        cameras = args.camera_ids if args.camera_ids else range(args.cameras)
        triples = [(frame, camera)
                   for frame in range(args.frames)
                   for camera in cameras]
        chunks = [(render_dir, left, right, triples[i:i + PAIRS_PER_JOB])
                  for i in range(0, len(triples), PAIRS_PER_JOB)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [row for part in pool.map(evaluate_chunk, chunks)
                       for row in part]

        full, cont, fgs, cover = [], [], [], []
        mag_total = 0
        px_total = 0
        mag_per_frame = {}
        cam_fg = {}
        canvas = None
        missing = 0
        for frame, camera, values, status in results:
            if values is None:
                if status == 1:
                    missing += 1
                continue
            v_full, v_cont, v_fg, mag, cov, w, h = values
            if canvas is None:
                canvas = "%dx%d" % (w, h)
            full.append(v_full)
            cont.append(v_cont)
            fgs.append(v_fg)
            cover.append(cov)
            mag_total += mag
            px_total += w * h
            mag_per_frame[frame] = mag_per_frame.get(frame, 0) + mag
            cam_fg.setdefault(camera, []).append(v_fg)

        if not full:
            print("%-22s  (no renders; %d missing files)" % (label, missing))
            continue

        print("%-22s %9s %8.2f %8.2f %8.2f %10d %7.4f%%" %
              (label, canvas, np.mean(full), np.mean(cont), np.mean(fgs),
               mag_total, 100.0 * mag_total / max(px_total, 1)))

        if args.per_frame:
            print("    per-frame magenta pixels:")
            for frame in sorted(mag_per_frame):
                print("      frame %2d : %d" % (frame, mag_per_frame[frame]))

        if args.per_camera:
            worst = sorted(cam_fg.items(), key=lambda kv: np.mean(kv[1]))[:5]
            print("    worst cameras by foreground PSNR:")
            for camera, vals in worst:
                print("      cam %2d : fg PSNR %6.2f (min %6.2f)" %
                      (camera, np.mean(vals), np.min(vals)))


if __name__ == "__main__":
    main()
