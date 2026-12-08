#!/usr/bin/env python3
"""How many oversized Gaussians are in front of the face?

The CPU splat shows the face as a handful of huge discs.  This counts them
properly: project every Gaussian of a checkpoint onto camera 3, turn its
scale into a screen radius in pixels (3 sigma), and report the tail.

    usage: giant_discs.py --run label=ckt_dir:prepared_dir [...]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, sigmoid  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402

SH_C0 = 0.28209479177387814


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label=ckt_dir:prepared_dir")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--camera", type=int, default=3)
    ap.add_argument("--gt", required=True, help="GT png, for the face mask")
    ap.add_argument("--face-box", required=True,
                    help="x0,y0,x1,y1 of the face in the GT, to count the giants on the face")
    args = ap.parse_args()

    from PIL import Image
    gt = np.asarray(Image.open(args.gt).convert("RGB"), np.float64)
    x0, y0, x1, y1 = [int(v) for v in args.face_box.split(",")]

    print("face box %s   脸区域 %d px" % (args.face_box, (x1 - x0) * (y1 - y0)))
    print("%-20s %8s %10s %10s %12s %12s %10s %12s" %
          ("run", "点数", "3σ半径中位", "3σ半径>40px", "脸上3σ半径>40px", "脸上覆盖倍数",
           "脸上点数", "脸占视锥%"))
    for spec in args.run:
        label, rest = spec.split("=", 1)
        ckt, prepared = rest.split(":")
        cam = load_render_cameras(prepared, stage=2)[args.camera]

        d = read_ply(os.path.join(ckt, "point_cloud_%d.ply" % args.frame))
        xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
        scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
        opa = sigmoid(d["opacity"])
        u, v, z = project(xyz, cam)
        ok = np.isfinite(u) & np.isfinite(v) & (z > 1e-6)

        # a Gaussian of scale s at depth z covers roughly 3*s*fx/z pixels in
        # diameter (isotropic approximation: good enough for a tail count)
        smax = scl.max(axis=1)
        diam = 3.0 * smax * cam["fx"] / np.maximum(z, 1e-6)

        on_face = ok & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
        big = ok & (diam > 40)
        bigf = on_face & (diam > 40)

        # how many times do the face giants cover the face area?
        area = np.pi * (diam[bigf] / 2.0) ** 2
        cover = area.sum() / max((x1 - x0) * (y1 - y0), 1)

        print("%-20s %8d %10.1f %10d %12d %12.1f %10d %11.2f%%" %
              (label, int(ok.sum()), np.median(diam[ok]), int(big.sum()),
               int(bigf.sum()), cover, int(on_face.sum()),
               100.0 * on_face.sum() / max(ok.sum(), 1)))
        if bigf.sum():
            sel = np.nonzero(bigf)[0][np.argsort(-diam[bigf])][:5]
            print("      脸上最大的几个高斯:")
            for i in sel:
                print("        idx %7d  3σ半径 %7.1f px  opacity %.3f  z %.3f" %
                      (i, diam[i], opa[i], z[i]))


if __name__ == "__main__":
    main()
