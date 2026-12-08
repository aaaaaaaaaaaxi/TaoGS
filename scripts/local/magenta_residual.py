#!/usr/bin/env python3
"""What is left of the magenta artefact after the DC floor projection?

The projection lifts every DC channel of every Gaussian to at least
``margin`` in rendered RGB units, so no point can be clamped any more.  The
question this script answers is what the *residual* magenta is made of: if the
green of the magenta pixels is still exactly zero, something else clamps it
(the higher-order SH terms, the alpha blending); if it sits at the projection
floor (0.01 -> 2.6/255), then the magenta is the blend of floor-green points
with high red and blue.

Usage:
    magenta_residual.py --run "LABEL=RENDER_DIR" --frames 9 --cameras 4
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402

SH_C0 = 0.28209479177387814
FLOOR = 0.01 * 255.0          # the projection floor in 8-bit units


def magenta_pixels(render_dir, frame, camera):
    g = os.path.join(render_dir, "gt", "%d_%d.png" % (frame, camera))
    r = os.path.join(render_dir, "render", "%d_%d.png" % (frame, camera))
    if not (os.path.exists(g) and os.path.exists(r)):
        return None
    gi = np.asarray(Image.open(g).convert("RGB"), np.float64)
    ri = np.asarray(Image.open(r).convert("RGB"), np.float64)
    fg = gi.min(axis=2) < 250
    bright = fg & (gi.min(axis=2) >= 170)
    if not bright.any():
        return None
    # the artefact: the render lost a lot of green where the GT is bright
    bad = bright & (ri[:, :, 1] < gi[:, :, 1] - 30)
    if not bad.any():
        return None
    return gi[bad], ri[bad], int(bright.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=4)
    args = ap.parse_args()

    for spec in args.run:
        label, render_dir = spec.split("=")
        print("=" * 96)
        print("%s   (%s)" % (label, render_dir))
        print("=" * 96)
        print("%-9s %7s %7s | %-22s | %-22s | %6s %6s" % (
        "frame", "品红%", "亮布%", "GT R/G/B 中位", "渲染 R/G/B 中位",
        "G<40", "G<80"))
        for frame in range(args.frames):
            for camera in range(args.cameras):
                out = magenta_pixels(render_dir, frame, camera)
                if out is None:
                    continue
                gi, ri, nbright = out
                share = 100.0 * len(ri) / max(nbright, 1)
                if share < 1.0:
                    continue
                deep = 100.0 * float((ri[:, 1] < 40).mean())
                mid = 100.0 * float((ri[:, 1] < 80).mean())
                print("%-9s %6.1f%% %6.1f%% | %5.0f %5.0f %5.0f      | %5.0f %5.0f %5.0f      | %5.1f%% %5.1f%%"
                      % ("%d_%d" % (frame, camera), share, 100.0,
                         np.median(gi[:, 0]), np.median(gi[:, 1]), np.median(gi[:, 2]),
                         np.median(ri[:, 0]), np.median(ri[:, 1]), np.median(ri[:, 2]),
                         deep, mid))
        print()

    # the green distribution of the model itself
    print("=" * 96)
    print("模型内部的绿通道分布 (渲染值, SH_C0*f_dc + 0.5)")
    print("=" * 96)
    for spec in args.run:
        label, render_dir = spec.split("=")
        root = os.path.dirname(render_dir.rstrip("/"))
        for rel in ("run/appearance/ckt/point_cloud_0.ply",
                    "run/appearance/ckt/point_cloud_9.ply",
                    "run/motion/track/ckt/point_cloud_0.ply"):
            path = os.path.join(root, rel)
            if not os.path.exists(path):
                continue
            rgb = load_ply_dc(path) * SH_C0 + 0.5
            g = rgb[:, 1]
            at_floor = float((g <= 0.01 + 1e-4).mean()) * 100
            print("%-28s %-38s 点数 %7d  G 中位 %.4f  G 最小 %.4f  贴投影下界(<=0.01) %5.1f%%"
                  % (label, rel.split("/")[-1], len(rgb),
                     float(np.median(g)), float(g.min()), at_floor))


if __name__ == "__main__":
    main()
