#!/usr/bin/env python3
"""Per-region coverage report: how many Gaussians paint a region, and how big.

A region that is covered by a handful of Gaussians whose footprint is many
times the area of the region can only render as a soft blob.  This script
compares regions of the same frame (for instance the fast-moving sleeve and
the face) and prints, for each of them, the number of Gaussians that land
there, their screen radius, and how many times they over-cover the region.

    usage: region_report.py --ply CK.ply --prepared P --camera 1 \
        --region name:x0,y0,x1,y1 [name:x0,y0,x1,y1 ...]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, sigmoid  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402

SH_C0 = 0.28209479177387814


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--region", action="append", required=True,
                    help="name:x0,y0,x1,y1 in pixels")
    ap.add_argument("--gt", default=None)
    args = ap.parse_args()

    cam = load_render_cameras(args.prepared, stage=2)[args.camera]
    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    opa = sigmoid(d["opacity"])
    dc = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
    rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)

    u, v, z = project(xyz, cam)
    rad = 3.0 * scl.max(axis=1) * cam["fx"] / np.maximum(z, 1e-6)
    inframe = np.isfinite(u) & np.isfinite(v) & (z > 1e-6) & \
        (u >= 0) & (u < cam["width"]) & (v >= 0) & (v < cam["height"])

    print("checkpoint %s   camera %d" % (args.ply, args.camera))
    for spec in args.region:
        name, box = spec.split(":", 1)
        x0, y0, x1, y1 = [int(v) for v in box.split(",")]
        area = max((x1 - x0) * (y1 - y0), 1)
        sel = inframe & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
        idx = np.nonzero(sel)[0]
        # the Gaussian is really "in" the region only if a decent part of it is
        big = idx[rad[idx] > 10]
        cover = np.pi * (rad[idx] / 2.0) ** 2
        print()
        print("[%s] box %s  area %d px" % (name, box, area))
        print("   Gaussians with their centre in the box: %d" % len(idx))
        if len(idx):
            print("   their 3 sigma radius: median %.1f px, 90%% %.1f px, max %.1f px" %
                  (np.median(rad[idx]), np.percentile(rad[idx], 90), rad[idx].max()))
            print("   their footprint sum / box area = %.1f x" % (cover.sum() / area))
            print("   their opacity: median %.3f" % np.median(opa[idx]))
        if len(big):
            print("   of which %d have a radius > 10 px" % len(big))
            print("   colour of the box: median rgb (%.2f,%.2f,%.2f)" %
                  tuple(np.median(rgb[idx], axis=0)))
        else:
            print("   (all radii <= 10 px: the region is painted by small Gaussians)")


if __name__ == "__main__":
    main()
