"""Does the frame-0 anchor actually hold the points where they started?

Compares the trained frame-0 checkpoint with the EDGS seed cloud two ways:

  * index-wise   -- same index in both files (valid only if densify/prune did
                    not reorder the points)
  * nearest-seed -- KD-tree distance to the closest seed, which is what the
                    drift metric in frame0_geometry_stats.py reports

If the index-wise distance is small while the nearest-seed distance is large,
the two point sets are no longer in correspondence and the drift metric is
measuring something other than "how far the points travelled".
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402


def xyz_of(d):
    return np.stack([d["x"], d["y"], d["z"]], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    s = xyz_of(read_ply(args.seed))
    c = xyz_of(read_ply(args.ckpt))
    print("种子 %d 点, 检查点 %d 点" % (len(s), len(c)))

    tree = cKDTree(s)
    dist, idx = tree.query(c)
    print("最近种子距离   : 中位 %.4f  均值 %.4f  p90 %.4f  最大 %.4f" %
          (np.median(dist), dist.mean(), np.percentile(dist, 90), dist.max()))

    if len(s) == len(c):
        idx_w = np.linalg.norm(c - s, axis=1)
        print("同下标距离     : 中位 %.4f  均值 %.4f  最大 %.4f" %
              (np.median(idx_w), idx_w.mean(), idx_w.max()))
        print("同下标平方均值 : %.6f   (锚点损失 anchor_pos 记录的就是这个量)" %
              float((idx_w ** 2).mean()))
        same = np.mean(idx == np.arange(len(c)))
        print("最近种子下标 == 同下标 的比例: %.2f%%" % (100 * same))
    else:
        print("点数不同，跳过同下标比较")


if __name__ == "__main__":
    main()
