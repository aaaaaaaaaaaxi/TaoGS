#!/usr/bin/env python3
"""Show exactly what --first_frame_color_margin does, on the real seeds.

Takes an EDGS initialisation, applies the same operation as
``GaussianModel.clamp_features_dc_floor`` and reports, per channel, how many
values were lifted and what the rendered colour changed from.

    python color_margin_demo.py \\
        --ply output/lilang_870_880_white_fix2/run/motion/track/edgs_init/point_cloud_0.ply \\
        --margin 0.01
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402

SH_C0 = 0.28209479177387814


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()

    dc = load_ply_dc(args.ply)                 # (N,3) f_dc
    lower_bound = (args.margin - 0.5) / SH_C0
    before_rgb = dc * SH_C0 + 0.5

    print("原始种子: 点数 %d" % len(dc))
    print("  f_dc 边界 (RGB=0)      = %.6f" % (-0.5 / SH_C0))
    print("  margin %.4f -> 下界     = %.6f" % (args.margin, lower_bound))
    print("  下界渲染回 RGB          = %.6f  (= %.2f/255)" % (
        lower_bound * SH_C0 + 0.5, (lower_bound * SH_C0 + 0.5) * 255))
    print()
    for c, name in enumerate("RGB"):
        v = dc[:, c]
        lifted = v < lower_bound
        print("  通道 %s: 被抬起 %6d 个 (%.1f%%)   原始 f_dc 最小 %.4f -> 抬到 %.4f"
              % (name, int(lifted.sum()), 100.0 * lifted.mean(),
                 float(v.min()), float(max(v.min(), lower_bound))))
        if lifted.any():
            uniq = np.unique(np.round(v[lifted], 4))
            print("          被抬起的原始取值(前5个): %s" % uniq[:5])
    print()

    # the operation itself
    after = np.maximum(dc, lower_bound)
    after_rgb = after * SH_C0 + 0.5
    changed = (before_rgb != after_rgb).any(axis=1)
    print("操作 = dc.clamp_(min=%.6f)   ->   %d/%d 个点有通道被改变"
          % (lower_bound, int(changed.sum()), len(dc)))
    print()

    # a few real examples
    idx = np.where(changed)[0][:args.examples]
    print("%-6s %-22s %-22s" % ("点", "抬之前 渲染RGB", "抬之后 渲染RGB"))
    for i in idx:
        b = before_rgb[i]
        a = after_rgb[i]
        ch = "RGB"[int(np.argmin(b))]
        print("%-6d (%3.0f,%3.0f,%3.0f)  ->  (%5.2f,%5.2f,%5.2f)   抬高的是 %s 通道"
              % (i, b[0], b[1], b[2], a[0], a[1], a[2], ch))
    print()
    print("渲染值变化幅度: 中位 %.3f/255   最大 %.3f/255"
          % (float(np.median(np.abs(after_rgb - before_rgb)) * 255),
             float(np.abs(after_rgb - before_rgb).max() * 255)))


if __name__ == "__main__":
    main()
