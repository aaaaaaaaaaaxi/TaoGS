#!/usr/bin/env python3
"""Per-frame detail table for a TaoGS render directory.

For every (frame, camera) it reports the PSNR against the ground truth, the
foreground IoU, and the share of the bright foreground fabric that turned
magenta in the render.  The magenta share is the visible symptom of the green
channel collapse: the rasteriser clamps a clamped channel to zero, so a
Gaussian whose green is stuck at zero renders as pure magenta (R and B high,
G zero) instead of the white/grey of the garment.

Usage:
  python per_frame_table.py --render-dir <dir> [--label NAME] [--frames 10] [--cameras 4]
"""
import argparse
import os

import numpy as np
from PIL import Image


def psnr(a, b):
    mse = ((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0


def iou(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    fa, fb = a.min(axis=2) < 250, b.min(axis=2) < 250
    union = (fa | fb).sum()
    return (fa & fb).sum() / union if union else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-dir", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=4)
    args = ap.parse_args()

    label = args.label or os.path.basename(os.path.normpath(args.render_dir))
    print("== %s  (%s)" % (label, args.render_dir))
    print("   %-8s %-5s %9s %8s %10s %9s" %
          ("frame", "cam", "PSNR(dB)", "IoU(%)", "品红占比%", "dG"))
    rows = []
    for frame in range(args.frames):
        for camera in range(args.cameras):
            gp = os.path.join(args.render_dir, "gt", "%d_%d.png" % (frame, camera))
            rp = os.path.join(args.render_dir, "render", "%d_%d.png" % (frame, camera))
            if not (os.path.exists(gp) and os.path.exists(rp)):
                continue
            g = np.asarray(Image.open(gp).convert("RGB"), np.float64)
            r = np.asarray(Image.open(rp).convert("RGB"), np.float64)
            fg = g.min(axis=2) < 250
            cloth = fg & (g.min(axis=2) >= 170)
            if cloth.any():
                mag = float((cloth & (r[:, :, 1] < g[:, :, 1] - 30)).sum()
                            / cloth.sum() * 100)
                dg = float((r[:, :, 1] - g[:, :, 1])[cloth].mean())
            else:
                mag, dg = 0.0, 0.0
            p = psnr(g, r)
            i = iou(g, r) * 100
            rows.append((p, i, mag, dg))
            print("   %-8d %-5d %9.2f %8.2f %10.1f %9.0f" %
                  (frame, camera, p, i, mag, dg))
    if rows:
        a = np.array(rows, np.float64)
        print("   %-14s %9.2f %8.2f %10.1f %9.0f" %
              ("MEAN", a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()))
    print()


if __name__ == "__main__":
    main()
