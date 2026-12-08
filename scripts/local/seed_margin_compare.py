#!/usr/bin/env python3
"""How close are the EDGS seeds to the rasteriser's zero clamp?

The EDGS initialisation samples the colour of the source pixel at every
keypoint.  A source pixel whose green channel is zero produces a seed whose
green sits exactly on the clamp boundary, and the rasteriser hands a clamped
channel a zero gradient -- so the colour of that point can never be recovered.

This script reports that distance for any number of EDGS initialisations, so
two sequences can be compared at the seed level.

    python seed_margin_compare.py \\
        --seed "lilang=output/lilang_870_880_white_fix2/run/motion/track/edgs_init/point_cloud_0.ply" \\
        --seed "magic2=output/taogs_magic2/run/motion/track/edgs_init/point_cloud_0.ply"
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402

SH_C0 = 0.28209479177387814
BOUNDARY = -0.5 / SH_C0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="append", required=True, metavar="LABEL=PLY")
    args = ap.parse_args()

    print("%-12s %8s %12s %10s %12s %12s %10s" % (
        "序列", "点数", "渲染绿中位", "绿<=0", "距边界<=0.01", "距边界<=0.05", "f_dc绿中位"))
    for spec in args.seed:
        label, path = spec.split("=")
        if not os.path.exists(path):
            print("%-12s  (缺少 %s)" % (label, path))
            continue
        dc = load_ply_dc(path)
        rgb = dc * SH_C0 + 0.5
        g = rgb[:, 1]
        d = np.abs(g - 0.0)
        print("%-12s %8d %12.4f %9.2f%% %11.2f%% %11.2f%% %10.4f" % (
            label, len(dc), float(np.median(g)),
            100.0 * float((g <= 0).mean()),
            100.0 * float((d <= 0.01).mean()),
            100.0 * float((d <= 0.05).mean()),
            float(np.median(dc[:, 1]))))
    print()
    print("边界 = RGB2SH(0) = %.6f (渲染值 0)；渲染绿中位越接近 0 越贴边" % BOUNDARY)


if __name__ == "__main__":
    main()
