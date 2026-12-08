"""Where did the frame-0 points actually go?

Prints centroid, extent and the mutual displacement of the EDGS seed cloud and
the trained frame-0 checkpoint, so that "the points drifted" can be separated
into "the points moved" and "the two clouds are not in the same place".
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402


def xyz_of(d):
    return np.stack([d["x"], d["y"], d["z"]], axis=1)


def describe(name, p):
    c = p.mean(axis=0)
    r = np.linalg.norm(p - c, axis=1)
    print("  %-10s n=%6d  质心 (%8.4f %8.4f %8.4f)  半径 中位 %.4f 最大 %.4f  "
          "bbox x[%.3f,%.3f] y[%.3f,%.3f] z[%.3f,%.3f]" % (
              name, len(p), c[0], c[1], c[2], np.median(r), r.max(),
              p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max(),
              p[:, 2].min(), p[:, 2].max()))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed-dense", default=None)
    args = ap.parse_args()

    s = xyz_of(read_ply(args.seed))
    c = xyz_of(read_ply(args.ckpt))
    print("== 种子 vs 训练后检查点")
    cs = describe("种子", s)
    cc = describe("检查点", c)
    print("  质心偏移 = %.4f (%.4f %.4f %.4f)  |偏移| = %.4f" % (
        cc[0] - cs[0], cc[0] - cs[0], cc[1] - cs[1], cc[2] - cs[2],
        np.linalg.norm(cc - cs)))
    if args.seed_dense:
        d = xyz_of(read_ply(args.seed_dense))
        cd = describe("EDGS dense", d)
        print("  dense 与 FPS 种子质心偏移 |%.4f|" % np.linalg.norm(cs - cd))


if __name__ == "__main__":
    main()
