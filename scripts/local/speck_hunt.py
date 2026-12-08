#!/usr/bin/env python3
"""Locate the magenta specks in a render and identify the Gaussians that make them.

The specks are pixels that are magenta in the render but not in the ground
truth.  This script lists them, then asks the checkpoint which Gaussians
project onto them and what their DC colour, scale and opacity are.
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


def magenta_mask(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 0.55) & (b > 0.45) & (g < 0.45) & (g < r - 0.25) & (g < b - 0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--render", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    rend = np.asarray(Image.open(args.render).convert("RGB"), np.float64) / 255.0
    gt = np.asarray(Image.open(args.gt).convert("RGB"), np.float64) / 255.0
    mr = magenta_mask(rend)
    mg = magenta_mask(gt)
    print("magenta pixels: render %d, ground truth %d, only-in-render %d" %
          (int(mr.sum()), int(mg.sum()), int((mr & ~mg).sum())))
    ys, xs = np.nonzero(mr & ~mg)
    if len(ys):
        print("  bounding box: x %d..%d  y %d..%d" %
              (xs.min(), xs.max(), ys.min(), ys.max()))
        # cluster them roughly by 32 px cells
        cells = {}
        for y, x in zip(ys, xs):
            cells[(x // 32, y // 32)] = cells.get((x // 32, y // 32), 0) + 1
        print("  %d cells of 32x32 contain them; the biggest:" % len(cells))
        for (cx, cy), n in sorted(cells.items(), key=lambda kv: -kv[1])[:12]:
            print("     cell x %4d..%4d y %4d..%4d : %d px" %
                  (cx * 32, cx * 32 + 31, cy * 32, cy * 32 + 31, n))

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

    # which Gaussians land on a speck?
    h, w = mr.shape
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    vi = np.clip(np.round(v).astype(int), 0, h - 1)
    on = inframe & mr[vi, ui]
    print()
    print("Gaussians projecting onto a render-only speck: %d" % int(on.sum()))
    sel = np.nonzero(on)[0]
    if len(sel):
        print("%8s %9s %9s %8s %8s  %s" %
              ("index", "3s rad", "depth", "opacity", "maxscale", "rgb @ (u,v)"))
        for i in sel[: args.top]:
            print("%8d %9.1f %9.3f %8.3f %8.2e  (%.2f,%.2f,%.2f) @ (%.0f,%.0f)" %
                  (i, rad[i], z[i], opa[i], scl[i].max(),
                   rgb[i, 0], rgb[i, 1], rgb[i, 2], u[i], v[i]))
        print("  their 3 sigma radius: median %.1f px" % np.median(rad[sel]))
        print("  their opacity:        median %.3f" % np.median(opa[sel]))
        print("  their DC rgb:         median (%.2f,%.2f,%.2f)" %
              tuple(np.median(rgb[sel], axis=0)))
        print("  their max scale:      median %.2e" % np.median(scl[sel].max(axis=1)))
        # Are they isolated (no neighbour within a few pixels) or on a surface?
        iu = np.round(u[sel]).astype(int)
        iv = np.round(v[sel]).astype(int)
        iu -= iu.min()
        iv -= iv.min()
        cells = set(zip((iu // 16).tolist(), (iv // 16).tolist()))
        print("  they occupy %d cells of 16x16 px" % len(cells))


if __name__ == "__main__":
    main()
