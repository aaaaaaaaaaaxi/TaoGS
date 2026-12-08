#!/usr/bin/env python3
"""Outlier census of a TaoGS checkpoint.

A Gaussian that sits far away from every other Gaussian is an outlier: it
covers a large part of the screen with its soft falloff and paints a blob on
the background.  This script measures the isolation of every point (distance
to its nearest neighbour) and reports the worst ones together with the
population statistics.

    usage: outlier_census.py --ply A.ply [--ply B.ply ...]
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, sigmoid  # noqa: E402

SH_C0 = 0.28209479177387814


def report(label, path, top=10):
    d = read_ply(path)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    opa = sigmoid(d["opacity"])
    dc = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
    rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)

    lo = xyz.min(axis=0)
    hi = xyz.max(axis=0)
    tree = cKDTree(xyz)
    nn = tree.query(xyz, k=2)[0][:, 1]

    print("%s  points=%d" % (label, len(xyz)))
    print("   bbox  x %.3f..%.3f  y %.3f..%.3f  z %.3f..%.3f" %
          (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
    print("   nearest-neighbour distance: median %.4f  99%% %.4f  99.9%% %.4f  max %.4f"
          % (np.median(nn), np.percentile(nn, 99), np.percentile(nn, 99.9), nn.max()))
    for thr in (0.05, 0.1, 0.2, 0.5, 1.0):
        n = int((nn > thr).sum())
        if n:
            print("     isolated by more than %5.2f: %7d (%.3f%%)" %
                  (thr, n, 100.0 * n / len(xd) if False else 100.0 * n / len(xyz)))
    sel = np.argsort(-nn)[:top]
    print("   the %d most isolated points:" % top)
    for i in sel:
        print("     #%7d  nn=%.4f  scale=%.2e  opacity=%.3f  rgb=(%.2f,%.2f,%.2f)  xyz=(%.2f,%.2f,%.2f)"
              % (i, nn[i], scl[i].max(), opa[i], rgb[i, 0], rgb[i, 1], rgb[i, 2],
                 xyz[i, 0], xyz[i, 1], xyz[i, 2]))
    return xyz, scl, opa, rgb, nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", action="append", required=True,
                    help="label=path.ply")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    for spec in args.ply:
        label, path = spec.split("=", 1)
        report(label, path, args.top)
        print()


if __name__ == "__main__":
    main()
