#!/usr/bin/env python3
"""Trace a set of Gaussians back to the seed cloud they came from.

Takes the Gaussians that a checkpoint has at a given 3D location and asks:
  * how big were they when the appearance stage created them (frame 0)?
  * what does the EDGS seed cloud say about the parent?
  * how long is the graph edge that produced them?

    usage: blob_origin.py --ply A.ply --prepared P --frame0 F0.ply --seeds S.ply
"""
import argparse
import os
import sys

import numpy as np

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
    ap.add_argument("--ply", required=True, help="the checkpoint that shows the blob")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--box", required=True,
                    help="x0,y0,x1,y1 in pixels: the region that shows the blob")
    ap.add_argument("--frame0", required=True, help="appearance checkpoint of frame 0")
    ap.add_argument("--seeds", required=True, help="EDGS seed cloud")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    cam = load_render_cameras(args.prepared, stage=2)[args.camera]
    x0, y0, x1, y1 = [int(v) for v in args.box.split(",")]

    xyz, scl, opa, rgb = load(args.ply)
    u, v, z = project(xyz, cam)
    rad = 3.0 * scl.max(axis=1) * cam["fx"] / np.maximum(z, 1e-6)
    sel = np.nonzero(np.isfinite(u) & np.isfinite(v) & (z > 1e-6) &
                     (u >= x0) & (u < x1) & (v >= y0) & (v < y1) &
                     (rad > 25))[0]
    sel = sel[np.argsort(-rad[sel])]
    print("Gaussians of the blob region with 3 sigma radius > 25 px: %d" % len(sel))
    print("%8s %8s %8s %8s %9s  %s" %
          ("index", "r(px)", "depth", "opacity", "maxscale", "rgb @ (u,v)"))
    for i in sel[: args.top]:
        print("%8d %8.1f %8.3f %8.3f %9.2e  (%.2f,%.2f,%.2f) @ (%.0f,%.0f)" %
              (i, rad[i], z[i], opa[i], scl[i].max(), rgb[i, 0], rgb[i, 1], rgb[i, 2],
               u[i], v[i]))

    if len(sel) == 0:
        return
    targets = xyz[sel[: args.top]]

    f0_xyz, f0_scl, f0_opa, f0_rgb = load(args.frame0)
    s_xyz, s_scl, s_opa, s_rgb = load(args.seeds)

    print()
    print("=== the same points in the appearance frame-0 checkpoint ===")
    for t in targets:
        d = np.linalg.norm(f0_xyz - t, axis=1)
        j = int(np.argmin(d))
        print("  frame0 #%7d  dist %.4f  scale %.2e  opacity %.3f  rgb (%.2f,%.2f,%.2f)"
              % (j, d[j], f0_scl[j].max(), f0_opa[j], f0_rgb[j, 0], f0_rgb[j, 1], f0_rgb[j, 2]))

    print()
    print("=== the nearest EDGS seed (the motion parent) ===")
    for t in targets:
        d = np.linalg.norm(s_xyz - t, axis=1)
        j = int(np.argmin(d))
        print("  seed   #%7d  dist %.4f  scale %.2e  opacity %.3f  rgb (%.2f,%.2f,%.2f)"
              % (j, d[j], s_scl[j].max(), s_opa[j], s_rgb[j, 0], s_rgb[j, 1], s_rgb[j, 2]))

    # how long are the graph edges around the seeds?
    print()
    d = np.linalg.norm(s_xyz[:, None, :] - s_xyz[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    print("nearest-neighbour distance inside the EDGS seed cloud:")
    print("  median %.5f  90%% %.5f  99%% %.5f  max %.5f" %
          (np.median(nn), np.percentile(nn, 90), np.percentile(nn, 99), nn.max()))
    print("  a child of the longest edge would be born with scale %.2e" %
          (0.5 * nn.max() * 0.9))


if __name__ == "__main__":
    main()
