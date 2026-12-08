"""Which Gaussians actually paint the magenta on the sleeve?

A Gaussian with scale 0.022 at fx=4858, z=2.7 covers a ~120 px radius disc, so
selecting points by their *centre* misses most of the coverage.  This script
therefore selects points whose projected disc (3 sigma) overlaps the rectangle
and reports the ones that dominate the compositing.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402

SH_C0 = 0.28209479177387814


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--camera-id", type=int, default=3)
    ap.add_argument("--box", type=int, nargs=4, required=True)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1) * SH_C0 + 0.5
    opa = sigmoid(d["opacity"])
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))

    cam = load_render_cameras(args.prepared, stage=2)[args.camera_id]
    u, v, z = project(xyz, cam)
    x0, y0, x1, y1 = args.box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    # 3 sigma screen radius of each Gaussian (max axis)
    rad = 3.0 * cam["fx"] * scl.max(axis=1) / np.maximum(z, 1e-6)
    dist = np.hypot(u - cx, v - cy)
    sel = np.isfinite(dist) & (dist <= rad) & (dist <= 400.0)

    print("== %s" % args.ply)
    print("   矩形中心 (%.0f,%.0f)  能覆盖它的点 %d / %d" % (cx, cy, int(sel.sum()), len(xyz)))
    if not sel.any():
        return
    idx = np.where(sel)[0]
    # dominance ~ opacity * screen area
    dom = opa[idx] * rad[idx] ** 2
    order = idx[np.argsort(-dom)][:args.top]
    print("   %-8s %-16s %-8s %-9s %s" % ("点idx", "RGB(钳位前)", "opacity", "屏幕3σ半径", "尺度"))
    for i in order:
        c = rgb[i]
        print("   %-8d (%6.3f,%6.3f,%6.3f) %8.4f %9.1f px  %.5f%s" % (
            i, c[0], c[1], c[2], opa[i], rad[i], scl[i].max(),
            "  <-- G被钳" if c[1] < 0 else ""))

    selc = np.clip(rgb[idx], 0, None)
    print("   覆盖点的加权颜色(按 opacity*面积): G 中位 %.4f   G<=0 占比 %.1f%%" % (
        float(np.median(selc[:, 1])), 100 * float((selc[:, 1] <= 0).mean())))


if __name__ == "__main__":
    main()
