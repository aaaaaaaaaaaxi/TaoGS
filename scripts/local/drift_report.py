#!/usr/bin/env python3
"""Does the appearance cloud drift away from the subject over the frames?

Two things are measured for a list of consecutive checkpoints:

  * the index-matched displacement (point i of frame N against point i of
    frame N-1) -- this is how the motion stage believes the points move, and
  * the nearest-neighbour displacement, which is what the geometry actually
    looks like.

A warp that is correct keeps the two comparable.  A warp that blends the
transforms of unrelated neighbours makes points travel far from where their
index says they should be.

    usage: drift_report.py --prepared P --ply N:path.ply [N:path.ply ...]
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, sigmoid  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402


def xyz_of(path):
    d = read_ply(path)
    return np.stack([d["x"], d["y"], d["z"]], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--ply", action="append", required=True, help="frame:path.ply")
    args = ap.parse_args()

    entries = []
    for spec in args.ply:
        frame, path = spec.split(":", 1)
        entries.append((int(frame), path))
    entries.sort()

    cam = load_render_cameras(args.prepared, stage=2)[args.camera]
    prev = None
    prev_frame = None
    print("%8s %9s %9s %9s %9s %9s %9s" %
          ("frame", "n", "matched", "nn-med", "nn-90%", "nn-max", "depth"))
    for frame, path in entries:
        cur = xyz_of(path)
        if prev is not None:
            k = min(len(prev), len(cur))
            matched = np.linalg.norm(cur[:k] - prev[:k], axis=1)
            tree = cKDTree(prev)
            nn = tree.query(cur, k=1)[0]
            u, v, z = project(cur, cam)
            inframe = np.isfinite(u) & np.isfinite(v) & (z > 1e-6)
            print("%8d %9d %9.4f %9.4f %9.4f %9.4f %9.3f" %
                  (frame, len(cur), np.median(matched), np.median(nn),
                   np.percentile(nn, 90), nn.max(),
                   np.median(z[inframe]) if inframe.any() else float("nan")))
        prev = cur
        prev_frame = frame


if __name__ == "__main__":
    main()
