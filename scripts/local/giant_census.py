#!/usr/bin/env python3
"""Track the oversized-Gaussian population through the stages of a run.

For every checkpoint given on the command line, project the cloud into the
camera that belongs to the frame it was trained on and report how many
Gaussians are big enough to paint a blob, and where they are.

    usage: giant_census.py --prepared PREP --camera 1 \
        --ply frame:path.ply [frame:path.ply ...]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, sigmoid  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402

SH_C0 = 0.28209479177387814


def describe(label, ply, cam):
    d = read_ply(ply)
    n = len(d["x"])
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    opa = sigmoid(d["opacity"])
    dc = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
    rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)

    u, v, z = project(xyz, cam)
    inframe = np.isfinite(u) & np.isfinite(v) & (z > 1e-6) & \
        (u >= 0) & (u < cam["width"]) & (v >= 0) & (v < cam["height"])
    rad = 3.0 * scl.max(axis=1) * cam["fx"] / np.maximum(z, 1e-6)

    big = inframe & (rad > 40)
    big_idx = np.nonzero(big)[0]
    print("%-28s points=%7d  in-frame=%6d  big(3s>40px)=%6d (%5.2f%%)  "
          "max 3s radius=%7.1f px  max scale=%.3e" %
          (label, n, int(inframe.sum()), int(big.sum()),
           100.0 * big.sum() / max(inframe.sum(), 1),
           rad[inframe].max() if inframe.any() else 0.0, scl.max()))
    if len(big_idx):
        order = big_idx[np.argsort(-rad[big_idx])]
        head = order[:5]
        print("      biggest: " + "  ".join(
            "#%d r=%.0fpx z=%.2f op=%.2f rgb=(%.2f,%.2f,%.2f)@(%.0f,%.0f)" %
            (i, rad[i], z[i], opa[i], rgb[i, 0], rgb[i, 1], rgb[i, 2], u[i], v[i])
            for i in head))
        # how much of the frame do the big ones cover?
        area = np.pi * (rad[big] / 2.0) ** 2
        print("      their combined footprint = %.2f megapixel (canvas %.2f)" %
              (area.sum() / 1e6, cam["width"] * cam["height"] / 1e6))
    return rad, inframe, u, v, rgb, opa, scl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--ply", action="append", required=True,
                    help="label:frame:path.ply")
    args = ap.parse_args()

    cams = load_render_cameras(args.prepared, stage=2)
    for spec in args.ply:
        label, frame, path = spec.split(":", 2)
        describe(label, path, cams[int(frame)])


if __name__ == "__main__":
    main()
