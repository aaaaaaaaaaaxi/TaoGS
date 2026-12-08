#!/usr/bin/env python3
"""Which Gaussians produce the residual magenta, and how big are they?

The projection keeps every DC channel at or above the floor, so a point that
ends up with a green channel on the floor and a high red and blue renders as
magenta.  This script isolates those points and reports their size next to
the rest of the model: if the magenta points are the big discs, then the
scale cap is not just an IoU problem, it is the magenta problem.

    python magenta_points.py --run output/lilang_870_880_white_fix3/run \\
        --frame 9
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402
from probe_gaussians import read_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--frame", type=int, nargs="+", default=[0, 9])
    ap.add_argument("--floor", type=float, default=0.0105,
                    help="rendered green at (or just under) the projection floor")
    args = ap.parse_args()

    for frame in args.frame:
        path = os.path.join(args.run, "appearance/ckt/point_cloud_%d.ply" % frame)
        if not os.path.exists(path):
            continue
        dc = load_ply_dc(path)
        d = read_ply(path)
        scale = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1)).max(axis=1)
        rgb = dc * SH_C0 + 0.5

        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        magenta = (g <= args.floor) & (r > 0.30) & (b > 0.30)
        n = len(rgb)
        print("=" * 96)
        print("外观帧 %d   点数 %d" % (frame, n))
        print("=" * 96)
        print("  品红点 (绿<=%.4f 且 R>0.30 且 B>0.30): %d 个 (%.2f%%)"
              % (args.floor, int(magenta.sum()), 100.0 * magenta.mean()))
        if magenta.any():
            m = scale[magenta]
            o = scale[~magenta]
            print("    尺度中位 %.5f   p90 %.5f   最大 %.5f" % (
                float(np.median(m)), float(np.percentile(m, 90)), float(m.max())))
            print("    渲染色中位 R %.3f  G %.4f  B %.3f" % (
                float(np.median(r[magenta])), float(np.median(g[magenta])),
                float(np.median(b[magenta]))))
        print("  其余点 尺度中位 %.5f   p90 %.5f   最大 %.5f" % (
            float(np.median(o)), float(np.percentile(o, 90)), float(o.max())))
        # how much of the model mass sits above a few scale thresholds
        for t in (0.005, 0.01, 0.015, 0.02):
            print("    尺度 > %.3f: 全部 %5.1f%%   品红点里 %5.1f%%" % (
                t, 100.0 * float((scale > t).mean()),
                100.0 * float((scale[magenta] > t).mean()) if magenta.any() else 0.0))
        print()


if __name__ == "__main__":
    main()
