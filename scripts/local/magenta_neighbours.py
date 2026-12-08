#!/usr/bin/env python3
"""Are the magenta points the blend of a red and a blue neighbour?

The edge densification interpolates a child's colour between its parent and
the neighbour it is placed towards:

    new_dc = parent_dc * (1 - w) + neighbour_dc * w

Between a saturated red garment (green pinned at the floor, high red) and the
blue embroidery (high blue) that blend is exactly a magenta.  This script
tests the consequence of that hypothesis: if the magenta points were created
by such a blend, their spatial neighbourhood must contain both red points and
blue points, while the magenta points themselves are neither.

    python magenta_neighbours.py --run output/lilang_870_880_white_fix3/run \\
        --frame 9 --k 16
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402
from probe_gaussians import read_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", default="appearance")
    ap.add_argument("--frame", type=int, default=9)
    ap.add_argument("--k", type=int, default=16)
    args = ap.parse_args()

    ply = os.path.join(args.run, args.stage, "ckt", "point_cloud_%d.ply" % args.frame)
    dc = load_ply_dc(ply)
    d = read_ply(ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float64)
    rgb = dc * SH_C0 + 0.5
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    # the magenta points: high red AND high blue, low green
    purple = (r > 0.30) & (b > 0.30) & (g < 0.30) & (np.abs(r - b) < 0.25)
    # the red cloth: high red, green pinned at the floor
    red = (r > 0.40) & (g <= 0.0105) & (b < 0.30)
    # the blue cloth: high blue, clearly more blue than red
    blue = (b > 0.45) & (b > r + 0.25)

    print("外观帧 %d   点数 %d" % (args.frame, len(rgb)))
    print("  紫色点 (R,B 高且 G 低)      %6d (%.2f%%)" % (int(purple.sum()), 100.0 * purple.mean()))
    print("  红袍点 (绿贴投影下界)        %6d (%.2f%%)" % (int(red.sum()), 100.0 * red.mean()))
    print("  蓝色点 (B 明显高于 R)        %6d (%.2f%%)" % (int(blue.sum()), 100.0 * blue.mean()))
    print()

    tree = cKDTree(xyz)
    idx = np.where(purple)[0]
    if not len(idx):
        print("没有紫色点")
        return
    _, nb = tree.query(xyz[idx], k=args.k + 1)
    nb = nb[:, 1:]                      # drop the point itself

    for name, mask in (("紫色点", purple), ("红袍点", red), ("蓝色点", blue)):
        sel = np.where(mask)[0]
        if not len(sel):
            continue
        _, n2 = tree.query(xyz[sel], k=args.k + 1)
        n2 = n2[:, 1:]
        print("%s 的 %d 近邻里：" % (name, len(sel)))
        print("   红袍邻居占比 %5.1f%%    蓝色邻居占比 %5.1f%%    紫邻居占比 %5.1f%%"
              % (100.0 * float(red[n2].mean()),
                 100.0 * float(blue[n2].mean()),
                 100.0 * float(purple[n2].mean())))
        print("   邻居绿中位 %.4f   红中位 %.3f   蓝中位 %.3f"
              % (float(np.median(g[n2])), float(np.median(r[n2])), float(np.median(b[n2]))))
    print()

    # how magenta would a blend of a red and a blue neighbour look like?
    print("红蓝插值会得到什么颜色（w = 1/3 和 1/2 两个子点位置）：")
    ri = np.where(red)[0]
    bi = np.where(blue)[0]
    for w in (1.0 / 3.0, 0.5):
        # every red point blended with every blue point, weighted by w
        rr = r[ri][:, None] * (1 - w) + r[bi][None, :] * w
        gg = g[ri][:, None] * (1 - w) + g[bi][None, :] * w
        bb = b[ri][:, None] * (1 - w) + b[bi][None, :] * w
        print("   w=%.3f  红中位 %.3f  绿中位 %.4f  蓝中位 %.3f   -> %s"
              % (w, float(np.median(rr)), float(np.median(gg)), float(np.median(bb)),
                 "是紫色 (G 低于 R 和 B)" if np.median(gg) < min(np.median(rr), np.median(bb))
                 else "不是紫色"))
        frac = float((gg < np.minimum(rr, bb)).mean()) * 100
        print("            插值结果里 %.1f%% 的组合满足 G < min(R,B)（即紫色）" % frac)


if __name__ == "__main__":
    main()
