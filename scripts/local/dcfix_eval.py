#!/usr/bin/env python3
"""Canvas-agnostic comparison of TaoGS renders: PSNR variants + magenta count.

The earlier evaluation scripts hard-coded the 1920x1080 letterboxed canvas.
This one derives the canvas from the image itself, so the 2048x1500 runs can
be compared against each other and against the 1920x1080 run without editing
any hard-coded coordinate.

Three PSNR variants are reported, because a whole-frame number alone cannot
separate the runs:

  * ``full``     every pixel of the canvas (the standard metric),
  * ``content``  only the columns that the run actually fills with content,
                 so a letterboxed run is not rewarded for its white padding,
  * ``fg``       only the pixels the ground truth marks as foreground, i.e.
                 the region where the runs depict the same subject.

The magenta criterion is the one used in the earlier rounds: a pixel whose red
and blue channels are both clearly visible while the green channel is nearly
zero.  That is the signature of the red/blue blend produced by the edge-based
densification.

Usage:
  python dcfix_eval.py --run "LABEL=RENDER_DIR" [--run ...]
  python dcfix_eval.py --run "LABEL=RENDER_DIR[LEFT:RIGHT]" ...
  python dcfix_eval.py --per-frame --per-camera --run ...
"""
import argparse
import os
import re

import numpy as np
from PIL import Image

MAGENTA_R = 90
MAGENTA_B = 90
MAGENTA_G = 40


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float64)


def psnr(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
        if a.size == 0:
            return None
    mse = ((a - b) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0


def magenta_mask(img):
    return ((img[:, :, 0] > MAGENTA_R) & (img[:, :, 2] > MAGENTA_B)
            & (img[:, :, 1] < MAGENTA_G))


def parse_run(spec):
    """LABEL=DIR or LABEL=DIR[LEFT:RIGHT] -> (label, dir, left, right)."""
    label, _, rest = spec.partition("=")
    m = re.match(r"^(?P<dir>.+?)(?:\[(?P<l>\d+):(?P<r>\d+)\])?$", rest)
    if not m:
        raise ValueError("cannot parse --run %r" % spec)
    d = m.group("dir")
    left = int(m.group("l")) if m.group("l") else None
    right = int(m.group("r")) if m.group("r") else None
    return label, d, left, right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR[LEFT:RIGHT]")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=32)
    ap.add_argument("--camera-ids", type=int, nargs="+", default=None,
                    help="explicit camera IDs to evaluate (overrides --cameras)")
    ap.add_argument("--per-frame", action="store_true")
    ap.add_argument("--per-camera", action="store_true",
                    help="list the cameras with the worst foreground PSNR")
    args = ap.parse_args()

    header = "%-22s %9s %8s %8s %8s %10s %8s" % (
        "run", "canvas", "full", "content", "fg", "magenta", "mag%")
    print(header)
    print("-" * len(header))

    for spec in args.run:
        label, render_dir, left, right = parse_run(spec)
        cameras = args.camera_ids if args.camera_ids else range(args.cameras)
        full, cont, fgs, cover = [], [], [], []
        mag_total = 0
        px_total = 0
        mag_per_frame = {}
        cam_fg = {}
        canvas = None
        missing = 0

        for frame in range(args.frames):
            mag_frame = 0
            for camera in cameras:
                gp = os.path.join(render_dir, "gt", "%d_%d.png" % (frame, camera))
                rp = os.path.join(render_dir, "render", "%d_%d.png" % (frame, camera))
                if not (os.path.exists(gp) and os.path.exists(rp)):
                    missing += 1
                    continue
                g, r = load(gp), load(rp)
                h, w = g.shape[:2]
                if canvas is None:
                    canvas = "%dx%d" % (w, h)
                cmask = np.zeros((h, w), bool)
                cmask[:, left or 0:right or w] = True
                fmask = g.min(axis=2) < 250
                if not cmask.any() or not fmask.any():
                    continue
                mag = magenta_mask(r)
                mag_frame += int(mag.sum())
                px_total += h * w
                full.append(psnr(g, r))
                cont.append(psnr(g, r, cmask))
                v = psnr(g, r, fmask)
                fgs.append(v)
                cover.append(fmask.sum() / fmask.size * 100)
                cam_fg.setdefault(camera, []).append(v)
            mag_per_frame[frame] = mag_frame
            mag_total += mag_frame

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
