"""Which Gaussians produce the magenta on the white sleeve?

Loads the appearance checkpoint of a frame, projects it with the *rendering*
camera (prepared/transforms.json, stage 2 -- the same camera render.py uses)
and reports the attributes of the Gaussians that land inside a rectangle of
the rendered image.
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
    ap.add_argument("--prepared", required=True,
                    help="prepared dir that holds transforms.json")
    ap.add_argument("--camera-id", type=int, default=3)
    ap.add_argument("--box", type=int, nargs=4, required=True,
                    metavar=("X0", "Y0", "X1", "Y1"))
    args = ap.parse_args()

    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1) * SH_C0 + 0.5
    opa = sigmoid(d["opacity"]) if "opacity" in d else np.ones(len(xyz))
    if all(k in d for k in ("scale_0", "scale_1", "scale_2")):
        scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    elif "scale_0" in d:
        scl = np.exp(np.stack([d["scale_0"]] * 3, axis=1))
    else:
        scl = np.zeros((len(xyz), 3))

    cams = load_render_cameras(args.prepared, stage=2)
    cam = cams[args.camera_id]
    u, v, z = project(xyz, cam)
    x0, y0, x1, y1 = args.box
    sel = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    print("== %s" % args.ply)
    print("   总点数 %d，投影进 (%d,%d)-(%d,%d) 的点 %d" %
          (len(xyz), x0, y0, x1, y1, int(sel.sum())))
    if not sel.any():
        return

    c = rgb[sel]
    pre = c.copy()  # pre-clamp RGB
    post = np.clip(c, 0.0, None)
    print("   颜色(钳位后) R 中位 %.3f  G 中位 %.3f  B 中位 %.3f" %
          (np.median(post[:, 0]), np.median(post[:, 1]), np.median(post[:, 2])))
    print("   绿通道: 钳位率 %.2f%%   纯黑(RGB<=0) %.2f%%   品红样(R>0.3,G<=0,B>0.3) %.2f%%" %
          (100 * float((post[:, 1] <= 0).mean()),
           100 * float((post.max(axis=1) <= 0).mean()),
           100 * float(((post[:, 0] > 0.3) & (post[:, 1] <= 0) &
                        (post[:, 2] > 0.3)).mean())))
    print("   不透明度 中位 %.4f  >0.9 占比 %.2f%%" %
          (np.median(opa[sel]), 100 * float((opa[sel] > 0.9).mean())))
    print("   尺度 最大轴 中位 %.5f  最大 %.5f  >0.01 占比 %.2f%%" %
          (np.median(scl[sel].max(axis=1)), scl[sel].max(),
           100 * float((scl[sel].max(axis=1) > 0.01).mean())))
    print("   深度 z 中位 %.3f m" % np.median(z[sel]))


if __name__ == "__main__":
    main()
