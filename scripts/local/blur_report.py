#!/usr/bin/env python3
"""Blur / residual report of a rendered frame against its ground truth.

The report is per region: the mean absolute gradient ("sharpness") of the
render and of the ground truth, plus the residual energy.  A region where the
render is much softer than the ground truth is painted by too few, too large
Gaussians; a region with a large residual but the same sharpness is
mis-coloured or mis-placed.

    usage: blur_report.py --render render.png --gt gt.png \
        --region name:x0,y0,x1,y1 [...]
"""
import argparse

import numpy as np
from PIL import Image


def sharpness(rgb):
    g = rgb.mean(axis=2)
    gx = np.abs(np.diff(g, axis=1))
    gy = np.abs(np.diff(g, axis=0))
    return 0.5 * (gx.mean() + gy.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--region", action="append", required=True)
    args = ap.parse_args()

    r = np.asarray(Image.open(args.render).convert("RGB"), np.float64)
    g = np.asarray(Image.open(args.gt).convert("RGB"), np.float64)
    diff = np.abs(r - g).max(axis=2)

    print("%-22s %10s %10s %8s %10s %10s" %
          ("region", "sharp(gt)", "sharp(rn)", "ratio", "MAE", "maxdiff"))
    for spec in args.region:
        name, box = spec.split(":", 1)
        x0, y0, x1, y1 = [int(v) for v in box.split(",")]
        sr = sharpness(r[y0:y1, x0:x1])
        sg = sharpness(g[y0:y1, x0:x1])
        d = diff[y0:y1, x0:x1]
        print("%-22s %10.2f %10.2f %8.2f %10.2f %10d" %
              (name, sg, sr, sr / max(sg, 1e-6), d.mean(), d.max()))

    print()
    print("whole frame: sharpness gt %.2f render %.2f   MAE %.2f   "
          "pixels > 24: %d (%.2f%%)" %
          (sharpness(g), sharpness(r), diff.mean(), int((diff > 24).sum()),
           100.0 * (diff > 24).sum() / diff.size))


if __name__ == "__main__":
    main()
