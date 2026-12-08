#!/usr/bin/env python3
"""Foreground-only PSNR/IoU comparison between a stretched and a letterboxed run.

The letterboxed run pads the sides of the canvas with white, so roughly a
quarter of its pixels are padding that is white in both the render and the
ground truth.  Those pixels are trivially reproduced and inflate the whole-frame
PSNR, so a whole-frame number cannot be compared against the stretched run.
This script therefore reports three variants:

  * ``full``     - every pixel of the canvas (what the standard metric does),
  * ``content``  - only the column range that the letterboxed run actually
                    fills with image content,
  * ``fg``       - only the pixels that the ground truth marks as foreground,
                    which is the only region where the two runs depict the same
                    subject.

Usage:
  python compare_fg_psnr.py --run "LABEL=RENDER_DIR" ...
"""
import argparse
import os

import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float64)


def psnr(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
        if a.size == 0:
            return None
    mse = ((a - b) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=4)
    ap.add_argument("--content-left", type=int, default=0,
                    help="left padding column of the letterboxed run")
    ap.add_argument("--content-right", type=int, default=1920)
    args = ap.parse_args()

    print("%-26s %10s %10s %10s %10s" %
          ("run", "full", "content", "fg", "fg占画面%"))
    for spec in args.run:
        label, _, render_dir = spec.partition("=")
        full, cont, fgs, cover = [], [], [], []
        for frame in range(args.frames):
            for camera in range(args.cameras):
                gp = os.path.join(render_dir, "gt", "%d_%d.png" % (frame, camera))
                rp = os.path.join(render_dir, "render", "%d_%d.png" % (frame, camera))
                if not (os.path.exists(gp) and os.path.exists(rp)):
                    continue
                g, r = load(gp), load(rp)
                h, w = g.shape[:2]
                cmask = np.zeros((h, w), bool)
                cmask[:, args.content_left:args.content_right] = True
                fmask = g.min(axis=2) < 250
                if not cmask.any() or not fmask.any():
                    continue
                full.append(psnr(g, r))
                cont.append(psnr(g, r, cmask))
                fgs.append(psnr(g, r, fmask))
                cover.append(fmask.sum() / fmask.size * 100)
        if not full:
            print("%-26s  (无渲染产物)" % label)
            continue
        print("%-26s %10.2f %10.2f %10.2f %10.1f" %
              (label, np.mean(full), np.mean(cont), np.mean(fgs), np.mean(cover)))


if __name__ == "__main__":
    main()
