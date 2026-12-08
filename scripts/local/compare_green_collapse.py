#!/usr/bin/env python3
"""Compare the per-channel colour collapse of several TaoGS runs.

For every run directory the script reports, for the motion frame-0 checkpoint
and the appearance frame-0 checkpoint, the share of Gaussians whose rendered
colour is clamped to zero in each channel.  A channel that is clamped for
almost every point cannot be recovered by the optimiser, because the rasteriser
uses ``max(SH(dc) + 0.5, 0)`` and the gradient vanishes inside the clamped
region.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402

SH_C0 = 0.28209479177387814


def describe(path):
    if not os.path.exists(path):
        return None
    rgb = load_ply_dc(path) * SH_C0 + 0.5
    return {
        "n": len(rgb),
        "mean": rgb.mean(axis=0),
        "clamped": (rgb <= 0).mean(axis=0) * 100.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RUN_DIR",
                    help="run root that holds motion/track/ckt and appearance/ckt")
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()

    stages = [
        ("motion  ckt", "motion/track/ckt/point_cloud_%d.ply" % args.frame),
        ("motion  cpc", "motion/track/cpc/point_cloud_%d.ply" % (args.frame + 1)),
        ("appear. ckt", "appearance/ckt/point_cloud_%d.ply" % args.frame),
    ]

    for stage, rel in stages:
        print("=== %s ===" % stage)
        print("   %-26s %8s %10s %10s %10s | %9s %9s %9s" %
              ("run", "points", "mean R", "mean G", "mean B",
               "R<=0%", "G<=0%", "B<=0%"))
        for spec in args.run:
            label, _, root = spec.partition("=")
            info = describe(os.path.join(root, rel))
            if info is None:
                print("   %-26s %8s" % (label, "missing"))
                continue
            print("   %-26s %8d %10.4f %10.4f %10.4f | %8.2f%% %8.2f%% %8.2f%%" %
                  (label, info["n"], info["mean"][0], info["mean"][1],
                   info["mean"][2], info["clamped"][0], info["clamped"][1],
                   info["clamped"][2]))
        print()


if __name__ == "__main__":
    main()
