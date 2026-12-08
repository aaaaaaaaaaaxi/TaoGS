#!/usr/bin/env python3
"""Rebuild the frame-0 edge children and look at their sizes.

The appearance stage creates every Gaussian of the final model as a child
placed on an edge of the motion graph:

    child   = parent + offset * (neighbour - parent),   offset in [1/3, 1/2]
    scale   = |offset * (neighbour - parent) * 0.9|

so the size of a child is the size of the graph edge it was born on.  This
script rebuilds that construction from the frame-0 motion cloud and reports
where the big children come from.

    usage: child_sizes.py --motion RUN/motion/track/ckt/point_cloud_0.ply \
        --prepared P --camera 1 --gt gt0.png --k 9
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, sigmoid  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--scale", type=float, default=0.022)
    args = ap.parse_args()

    cam = load_render_cameras(args.prepared, stage=2)[args.camera]
    d = read_ply(args.motion)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    gt = np.asarray(Image.open(args.gt).convert("RGB"), np.float64)
    bg = gt.min(axis=2) > 250
    h, w = bg.shape[0], bg.shape[1]

    tree = cKDTree(xyz)
    dist, idx = tree.query(xyz, k=args.k + 1)
    dist, idx = dist[:, 1:], idx[:, 1:]        # drop the self match

    # the child scale for the largest offset the code can pick
    edge = dist
    scale_max_offset = 0.5 * edge * 0.9
    print("motion cloud: %d points" % len(xyz))
    print("graph edge length: median %.4f  90%% %.4f  99%% %.4f  max %.4f" %
          (np.median(edge), np.percentile(edge, 90), np.percentile(edge, 99), edge.max()))
    print("child scale at offset=1/2: median %.2e  99%% %.2e  max %.2e" %
          (np.median(scale_max_offset), np.percentile(scale_max_offset, 99),
           scale_max_offset.max()))
    big = scale_max_offset > args.scale * 0.5
    print("edges whose child would be born at scale > %.3f: %d of %d (%.3f%%)" %
          (args.scale * 0.5, int(big.sum()), big.size, 100.0 * big.sum() / big.size))

    # where do those children land?  child = parent + 0.4 * edge
    parent = np.repeat(np.arange(len(xyz)), args.k).reshape(-1, 1)
    nb = idx.reshape(-1)
    par = xyz[parent[:, 0]]
    vec = xyz[nb] - par
    child = par + 0.4 * vec
    cscale = (0.4 * np.linalg.norm(vec, axis=1) * 0.9)
    u, v, z = project(child, cam)
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    vi = np.clip(np.round(v).astype(int), 0, h - 1)
    valid = np.isfinite(u) & np.isfinite(v) & (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    onbg = valid & bg[vi, ui]
    print()
    print("children (offset=0.4) that land on the background: %d of %d (%.2f%%)" %
          (int(onbg.sum()), int(valid.sum()), 100.0 * onbg.sum() / max(valid.sum(), 1)))
    rad = 3.0 * cscale * cam["fx"] / np.maximum(z, 1e-6)
    print("their 3 sigma screen radius: median %.1f px, max %.1f px" %
          (np.median(rad[valid]), rad[valid].max()))
    b2 = valid & (cscale > args.scale * 0.5)
    print("the oversized children (scale > %.4f): %d, of which %d land on the background (%.0f%%)"
          % (args.scale * 0.5, int(b2.sum()), int((b2 & onbg).sum()),
             100.0 * (b2 & onbg).sum() / max(b2.sum(), 1)))
    if b2.sum():
        print("   their screen radius: median %.1f px, max %.1f px" %
              (np.median(rad[b2]), rad[b2].max()))
        print("   their footprint sum = %.1f megapixel (canvas %.2f)" %
              ((np.pi * (rad[b2] / 2.0) ** 2).sum() / 1e6, w * h / 1e6))


if __name__ == "__main__":
    main()
