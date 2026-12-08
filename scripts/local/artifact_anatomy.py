#!/usr/bin/env python3
"""Anatomy of the artefact in a rendered frame.

The render of one frame/camera pair shows two kinds of junk:

  * a big soft blob (a handful of oversized Gaussians), and
  * scattered magenta specks (isolated Gaussians with a wild DC colour).

This script projects a checkpoint into the camera that produced the image and
reports, for every Gaussian, its screen radius, its depth, its opacity and its
rendered DC colour, so that the two populations can be separated and traced
back to their origin.

    usage: artifact_anatomy.py --ply CK.ply --prepared PREP --frame 82 --camera 1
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
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--render", default=None, help="rendered png, for the residual")
    ap.add_argument("--gt", default=None, help="ground truth png")
    ap.add_argument("--magenta-min", type=float, default=0.15,
                    help="minimum rendered blue-to-red ratio of a magenta speck")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    cam = load_render_cameras(args.prepared, stage=2)[args.camera]
    d = read_ply(args.ply)
    n = len(d["x"])
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    opa = sigmoid(d["opacity"])
    dc = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
    rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)

    u, v, z = project(xyz, cam)
    valid = np.isfinite(u) & np.isfinite(v) & (z > 1e-6)
    inframe = valid & (u >= 0) & (u < cam["width"]) & (v >= 0) & (v < cam["height"])

    # screen radius of 3 sigma, using the largest scale of the Gaussian
    rad = 3.0 * scl.max(axis=1) * cam["fx"] / np.maximum(z, 1e-6)

    print("ply %s" % args.ply)
    print("points=%d  in front=%d  inside frame=%d  (frame %d, camera %d, %dx%d)" %
          (n, int(valid.sum()), int(inframe.sum()), args.frame, args.camera,
           cam["width"], cam["height"]))
    print("scale: min %.2e median %.2e max %.2e" %
          (scl.min(), np.median(scl), scl.max()))
    print("opacity: min %.3f median %.3f max %.3f" %
          (opa.min(), np.median(opa), np.max(opa)))

    # ---- population 1: oversized Gaussians -------------------------------
    print()
    print("=== oversized Gaussians (3 sigma radius > 40 px) ===")
    big = inframe & (rad > 40)
    print("count=%d (%.3f%% of the in-frame points)" %
          (int(big.sum()), 100.0 * big.sum() / max(inframe.sum(), 1)))
    if big.sum():
        order = np.argsort(-rad[big])[: args.top]
        sel = np.nonzero(big)[0][order]
        print("%8s %10s %10s %9s %8s  %s" %
              ("index", "3s radius", "depth", "opacity", "maxscale", "rgb/uv"))
        for i in sel:
            print("%8d %10.1f %10.3f %9.3f %8.2e  (%.0f,%.0f) rgb %.2f %.2f %.2f" %
                  (i, rad[i], z[i], opa[i], scl[i].max(),
                   u[i], v[i], rgb[i, 0], rgb[i, 1], rgb[i, 2]))
        # coverage of the biggest ones
        areas = np.pi * (rad[big] / 2.0) ** 2
        print("the %d largest cover %.1f megapixels of the %0.2f megapixel canvas" %
              (min(args.top, int(big.sum())), areas[order].sum() / 1e6,
               cam["width"] * cam["height"] / 1e6))

    # ---- population 2: magenta specks ------------------------------------
    print()
    print("=== magenta Gaussians (blue >> red in the rendered DC colour) ===")
    ratio = rgb[:, 2] / np.maximum(rgb[:, 0], 1e-6)
    mag = inframe & (ratio > args.magenta_min) & (rgb[:, 2] > 0.3)
    print("count=%d (%.3f%% of the in-frame points)" %
          (int(mag.sum()), 100.0 * mag.sum() / max(inframe.sum(), 1)))
    if mag.sum():
        sel = np.nonzero(mag)[0]
        print("%8s %10s %10s %9s  %s" %
              ("index", "3s radius", "depth", "opacity", "rgb/uv"))
        for i in sel[: args.top]:
            print("%8d %10.1f %10.3f %9.3f  (%.0f,%.0f) rgb %.2f %.2f %.2f" %
                  (i, rad[i], z[i], opa[i], u[i], v[i],
                   rgb[i, 0], rgb[i, 1], rgb[i, 2]))
        print("their 3 sigma radius: median %.1f px, max %.1f px" %
              (np.median(rad[mag]), rad[mag].max()))
        print("their opacity: median %.3f" % np.median(opa[mag]))
        print("their depth: median %.3f, 5%%..95%% %.3f..%.3f" %
              (np.median(z[mag]), np.percentile(z[mag], 5), np.percentile(z[mag], 95)))

    # ---- residual against the ground truth --------------------------------
    if args.render and args.gt:
        print()
        r = np.asarray(Image.open(args.render).convert("RGB"), np.float64)
        g = np.asarray(Image.open(args.gt).convert("RGB"), np.float64)
        diff = np.abs(r - g).max(axis=2)
        bad = diff > 24
        print("pixels differing from the GT by more than 24: %d" % int(bad.sum()))
        if bad.sum():
            ys, xs = np.nonzero(bad)
            print("  bounding box: x %d..%d  y %d..%d" %
                  (xs.min(), xs.max(), ys.min(), ys.max()))
        # which population covers the worst pixels?
        h, w = bad.shape
        gy, gx = np.mgrid[0:h, 0:w]
        for name, sel in (("big", big), ("magenta", mag)):
            if not sel.any():
                continue
            iu = np.clip(np.round(u[sel]).astype(int), 0, w - 1)
            iv = np.clip(np.round(v[sel]).astype(int), 0, h - 1)
            hit = bad[iv, iu]
            print("  %-8s points on a bad pixel: %d / %d (%.1f%%)" %
                  (name, int(hit.sum()), int(sel.sum()),
                   100.0 * hit.sum() / max(sel.sum(), 1)))


if __name__ == "__main__":
    main()
