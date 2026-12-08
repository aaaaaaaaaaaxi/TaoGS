#!/usr/bin/env python3
"""Crude CPU splat of a 3DGS checkpoint, used to identify which Gaussians
produce a visible artefact.

For every Gaussian the 2D footprint is the projection of its 3D covariance
ellipsoid; the ellipsoid is rasterised with the Gaussian's opacity and the
closest Gaussian per pixel wins (z-buffer).  This is an approximation of the
CUDA rasteriser (no view-dependent colour, no proper alpha compositing), but
it is enough to answer "which Gaussian is responsible for this blob".
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, load_camera, project, sigmoid  # noqa: E402

SH_C0 = 0.28209479177387814


def quat_to_rot(q):
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    s = 2.0 / max(n, 1e-12)
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([
        [1 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1 - (xx + yy)],
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--camera-id", type=int, required=True)
    ap.add_argument("--fx", type=float, required=True)
    ap.add_argument("--fy", type=float, required=True)
    ap.add_argument("--cx", type=float, default=960.0)
    ap.add_argument("--cy", type=float, default=540.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index-out", default=None)
    ap.add_argument("--max-scale", type=float, default=None,
                    help="only splat Gaussians whose largest scale is below this")
    ap.add_argument("--min-scale", type=float, default=None)
    ap.add_argument("--top", type=int, default=15,
                    help="how many largest Gaussians to list")
    args = ap.parse_args()

    cam = load_camera(args.cameras, args.camera_id)
    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    rgb = np.clip(np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
                  * SH_C0 + 0.5, 0.0, 1.0)
    opa = sigmoid(d["opacity"])
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    rot = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], axis=1)
    smax = scl.max(axis=1)

    keep = np.ones(len(xyz), bool)
    if args.max_scale is not None:
        keep &= smax <= args.max_scale
    if args.min_scale is not None:
        keep &= smax >= args.min_scale

    u, v, z = project(xyz, cam, args.fx, args.fy, args.cx, args.cy)
    valid = keep & np.isfinite(u) & np.isfinite(v) & (z > 1e-6)
    idx = np.nonzero(valid)[0]
    print("splat %d / %d 个高斯" % (len(idx), len(xyz)))

    H, W = 1080, 1920
    zbuf = np.full((H, W), np.inf)
    owner = np.full((H, W), -1, np.int64)

    order = idx[np.argsort(-smax[idx])]
    for i in order:
        R = quat_to_rot(rot[i])
        M = np.diag(scl[i]) @ R
        cov3 = M @ M.T
        J = np.array([[args.fx / z[i], 0.0, -args.fx * (xyz[i] - cam["C"])[0] / z[i] ** 2],
                      [0.0, args.fy / z[i], -args.fy * (xyz[i] - cam["C"])[1] / z[i] ** 2]])
        cov2 = J @ cov3 @ J.T
        cov2 += np.eye(2) * 0.3
        try:
            inv = np.linalg.inv(cov2)
        except np.linalg.LinAlgError:
            continue
        det = np.linalg.det(cov2)
        if det <= 0:
            continue
        rad = int(np.ceil(3.0 * np.sqrt(max(np.linalg.eigvalsh(cov2).max(), 1e-9))))
        u0, v0 = int(round(u[i])), int(round(v[i]))
        x0, x1 = max(u0 - rad, 0), min(u0 + rad + 1, W)
        y0, y1 = max(v0 - rad, 0), min(v0 + rad + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1) + 0.5
        ys = np.arange(y0, y1) + 0.5
        dx = (xs - u[i])[None, :]   # columns -> x
        dy = (ys - v[i])[:, None]   # rows    -> y
        e = inv[0, 0] * dx ** 2 + (inv[0, 1] + inv[1, 0]) * dx * dy \
            + inv[1, 1] * dy ** 2
        alpha = np.clip(opa[i] * np.exp(-0.5 * e), 0, 1)
        sub = zbuf[y0:y1, x0:x1]
        win = alpha > 0.03
        upd = win & (z[i] < sub)
        sub[upd] = z[i]
        owner[y0:y1, x0:x1][upd] = i

    img = np.ones((H, W, 3), np.float64)
    has = owner >= 0
    img[has] = rgb[owner[has]]
    Image.fromarray((img * 255).astype(np.uint8)).save(args.out)
    print("wrote %s  (覆盖 %.1f%% 像素)" % (args.out, 100.0 * has.mean()))

    if args.index_out:
        np.save(args.index_out, owner)

    # the largest Gaussians: these are the ones that produce soft blobs
    big = idx[np.argsort(-smax[idx])][:args.top]
    print("\n最大的 %d 个高斯:" % args.top)
    print("%6s %9s %9s %9s %8s %7s %7s %8s" %
          ("idx", "u", "v", "z", "scale", "R", "G", "B"))
    for i in big:
        print("%6d %9.1f %9.1f %9.3f %8.5f %7.3f %7.3f %8.3f" %
              (i, u[i], v[i], z[i], smax[i], rgb[i, 0], rgb[i, 1], rgb[i, 2]))


if __name__ == "__main__":
    main()
