#!/usr/bin/env python3
"""Are the magenta points the children that the edge densification creates?

Every frame the appearance stage runs ``edge_based_densify``: it places K
children along an edge and interpolates their colour between the parent and
its neighbour.  Between a saturated red garment (green pinned at the floor)
and the blue embroidery (high blue) that interpolation produces exactly a
magenta.

The children are appended at the end of the model, so a point that is new in
frame N has an index >= the number of points of frame N-1.  This script
splits the magenta points of frame N into "carried over" and "newly created".

    python magenta_children.py --run output/lilang_870_880_white_fix3/run \\
        --stage appearance --frames 1 2 3 9
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402

SH_C0 = 0.28209479177387814


def magenta_mask(rgb, floor=0.0105):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    return (g <= floor) & (r > 0.30) & (b > 0.30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", default="appearance")
    ap.add_argument("--frames", type=int, nargs="+", default=[1, 2, 3, 9])
    args = ap.parse_args()

    root = os.path.join(args.run, args.stage, "ckt")
    print("=" * 92)
    print("%s  品红点中【本帧新增子点】的占比" % args.stage)
    print("=" * 92)
    print("%-6s %9s %9s %10s %10s %12s" % (
        "帧", "总点数", "上帧点数", "新增点数", "品红点数", "品红里的新点"))
    for frame in args.frames:
        cur_p = os.path.join(root, "point_cloud_%d.ply" % frame)
        prev_p = os.path.join(root, "point_cloud_%d.ply" % (frame - 1))
        if not (os.path.exists(cur_p) and os.path.exists(prev_p)):
            continue
        cur = load_ply_dc(cur_p)
        prev = load_ply_dc(prev_p)
        rgb = cur * SH_C0 + 0.5
        mag = magenta_mask(rgb)
        n_prev = len(prev)
        new = np.zeros(len(cur), dtype=bool)
        new[min(n_prev, len(cur)):] = True
        n_mag = int(mag.sum())
        n_mag_new = int((mag & new).sum())
        share = 100.0 * n_mag_new / n_mag if n_mag else 0.0
        new_share = 100.0 * float(new.mean())
        print("%-6d %9d %9d %10d %10d %11.1f%% (新增点占全模型 %.1f%%)" % (
            frame, len(cur), n_prev, int(new.sum()), n_mag, share, new_share))
    print()


if __name__ == "__main__":
    main()
