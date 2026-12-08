#!/usr/bin/env python3
"""How tightly does the scale cap bind?

With the first-frame anchor in place the positions are pinned, so the
optimiser cannot improve the image by moving a Gaussian and compensates by
growing it instead.  The absolute scale cap then stops being a safety net
and becomes the thing that decides the size of every disc.  This script
reports how many Gaussians sit exactly on the cap.

Usage:
    scale_cap_check.py --run "LABEL=RUN_DIR" --cap 0.024292
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402


def load_scales(path):
    """Return the three scales (already exponentiated) of every Gaussian."""
    d = read_ply(path)
    return np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1)).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=RUN_DIR")
    ap.add_argument("--cap", type=float, required=True,
                    help="the absolute cap that was configured for the run")
    args = ap.parse_args()

    print("=" * 100)
    print("尺度上限的绑定程度 (最大轴 = exp(max(log scale))，上限 = %.6f)" % args.cap)
    print("=" * 100)
    for spec in args.run:
        label, root = spec.split("=")
        for rel in ("run/motion/track/ckt/point_cloud_0.ply",
                    "run/appearance/ckt/point_cloud_-1.ply",
                    "run/appearance/ckt/point_cloud_0.ply"):
            path = os.path.join(root, rel)
            if not os.path.exists(path):
                continue
            s = load_scales(path)
            max_axis = s.max(axis=1)
            at_cap = float((max_axis >= args.cap * 0.999).mean()) * 100
            print("%-14s %-34s 点数 %7d  最大轴 中位 %.6f  p90 %.6f  最大 %.6f  |  贴上限(>=99.9%%) %5.1f%%"
                  % (label, rel.split("/")[-1], len(s),
                     float(np.median(max_axis)),
                     float(np.percentile(max_axis, 90)),
                     float(max_axis.max()), at_cap))


if __name__ == "__main__":
    main()
