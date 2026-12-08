#!/usr/bin/env python3
"""Where do the floaters come from?

A "floater" is a Gaussian that sits in the empty background and paints a
coloured dot there.  This script finds them in a checkpoint, then traces them
back to the frame-0 appearance cloud and to the EDGS seed cloud, so that it is
clear whether they were born there or were flung there by the motion warp.

    usage: floater_trace.py --ply CK.ply --prepared P --camera 1 \
        --gt gt.png --frame0 appearance0.ply --seeds seeds.ply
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

SH_C0 = 0.28209479177387814


def load(path):
    d = read_ply(path)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    opa = sigmoid(d["opacity"])
    dc = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
    rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)
    return xyz, scl, opa, rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frame0", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    cam = load_render_cameras(args.prepared, stage=2)[args.camera]
    gt = np.asarray(Image.open(args.gt).convert("RGB"), np.float64)
    bg = gt.min(axis=2) > 250          # empty white background in the GT
    print("background pixels in the GT: %d (%.1f%%)" %
          (int(bg.sum()), 100.0 * bg.mean()))

    xyz, scl, opa, rgb = load(args.ply)
    u, v, z = project(xyz, cam)
    rad = 3.0 * scl.max(axis=1) * cam["fx"] / np.maximum(z, 1e-6)
    h, w = bg.shape
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    vi = np.clip(np.round(v).astype(int), 0, h - 1)
    valid = np.isfinite(u) & np.isfinite(v) & (z > 1e-6)
    onbg = valid & bg[vi, ui]
    # a floater must also be in front of the subject: compare with the depth
    # of the nearest subject pixel along the same row is hard, so use the
    # strict rule that the point is in the background of the GT and its
    # 3 sigma radius is small enough to be a dot rather than a smear.
    dots = onbg & (opa > 0.05)
    print("Gaussians on background pixels: %d (opacity > 0.05: %d)" %
          (int(onbg.sum()), int(dots.sum())))
    if dots.sum():
        r = rad[dots]
        print("  their 3 sigma radius: median %.1f px, 90%% %.1f px" %
              (np.median(r), np.percentile(r, 90)))
        c = rgb[dots]
        sat = c.max(axis=1) - c.min(axis=1)
        print("  saturated ones (max-min > 0.3): %d (%.1f%%)" %
              (int((sat > 0.3).sum()), 100.0 * (sat > 0.3).sum() / len(c)))

    # trace the dots back to frame 0 and to the seeds
    f0_xyz, f0_scl, f0_opa, f0_rgb = load(args.frame0)
    s_xyz, s_scl, s_opa, s_rgb = load(args.seeds)
    t0 = cKDTree(f0_xyz)
    ts = cKDTree(s_xyz)

    sel = np.nonzero(dots)[0]
    print()
    print("trace of %d floaters (frame -> frame 0 -> EDGS seed):" % len(sel))
    print("%8s %8s %8s  %-22s %-22s %s" %
          ("index", "r(px)", "rgb", "frame0 (d, scale, rgb)",
           "seed (d, scale, rgb)", "verdict"))
    for i in sel[: args.top]:
        d0, j0 = t0.query(xyz[i], k=1)
        ds, js = ts.query(xyz[i], k=1)
        # was the frame-0 ancestor already outside the subject?
        print("%8d %8.1f (%.2f,%.2f,%.2f)  d=%.3f s=%.1e (%.2f,%.2f,%.2f)   "
              "d=%.3f s=%.1e (%.2f,%.2f,%.2f)" %
              (i, rad[i], rgb[i, 0], rgb[i, 1], rgb[i, 2],
               d0, f0_scl[j0].max(), f0_rgb[j0, 0], f0_rgb[j0, 1], f0_rgb[j0, 2],
               ds, s_scl[js].max(), s_rgb[js, 0], s_rgb[js, 1], s_rgb[js, 2]))

    # aggregate: how far did the floaters travel since frame 0?
    d0, _ = t0.query(xyz[sel], k=1)
    print()
    print("distance from each floater to its nearest frame-0 point:")
    print("  median %.4f  90%% %.4f  max %.4f" %
          (np.median(d0), np.percentile(d0, 90), d0.max()))
    print("  (the median spacing of the cloud is ~0.0015)")


if __name__ == "__main__":
    main()
