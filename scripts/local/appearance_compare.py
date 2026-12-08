#!/usr/bin/env python3
"""Compare the appearance cloud of two runs at the same frame.

    usage: appearance_compare.py --run label:run_root:prepared_dir [--run ...] \
        --frames 0 9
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


def report(label, root, prepared, frames, gt_root=None):
    cam = load_render_cameras(prepared, stage=2)[1]
    print("=== %s ===" % label)
    for f in frames:
        p = os.path.join(root, "run", "appearance", "ckt", "point_cloud_%d.ply" % f)
        if not os.path.exists(p):
            print("  frame %d: 无检查点" % f)
            continue
        d = read_ply(p)
        xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
        scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
        opa = sigmoid(d["opacity"])
        dc = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
        rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)

        u, v, z = project(xyz, cam)
        rad = 3.0 * scl.max(axis=1) * cam["fx"] / np.maximum(z, 1e-6)
        h, w = 1500, 2048
        ui = np.clip(np.round(u).astype(int), 0, w - 1)
        vi = np.clip(np.round(v).astype(int), 0, h - 1)
        valid = np.isfinite(u) & np.isfinite(v) & (z > 1e-6) & \
            (u >= 0) & (u < w) & (v >= 0) & (v < h)

        # the ground truth of that frame, for the background mask
        gp = os.path.join(gt_root or root, "render", "gt", "%d_1.png" % f)
        if os.path.exists(gp):
            gt = np.asarray(Image.open(gp).convert("RGB"), np.float64)
            bg = gt.min(axis=2) > 250
            h, w = bg.shape
            ui = np.clip(np.round(u).astype(int), 0, w - 1)
            vi = np.clip(np.round(v).astype(int), 0, h - 1)
        else:
            bg = None

        sat = rgb.max(axis=1) - rgb.min(axis=1)
        mag = (rgb[:, 1] < rgb[:, 0] - 0.10) & (rgb[:, 1] < rgb[:, 2] - 0.10) & \
              (rgb[:, 0] > 0.3) & (rgb[:, 2] > 0.15)
        line = ("  frame %2d  点数 %7d | 不透明度中位 %.3f | 品红样点 %6d (%5.2f%%) | "
                "r>40px %6d" % (f, len(xyz), np.median(opa), int(mag.sum()),
                                100.0 * mag.sum() / len(xyz), int((valid & (rad > 40)).sum())))
        if bg is not None:
            onbg = valid & bg[vi, ui] & (opa > 0.05)
            line += (" | 背景浮空点 %6d (%4.1f%%) 其中饱和 %5d" %
                     (int(onbg.sum()), 100.0 * onbg.sum() / max(valid.sum(), 1),
                      int((onbg & (sat > 0.3)).sum())))
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label:run_root:prepared_dir")
    ap.add_argument("--frames", type=int, nargs="+", default=[0])
    ap.add_argument("--gt-root", default=None,
                    help="run root that holds render/gt (the prepared datasets are identical, so one run's ground truth serves both)")
    args = ap.parse_args()
    for spec in args.run:
        label, root, prepared = spec.split(":", 2)
        report(label, root, prepared, args.frames, args.gt_root)


if __name__ == "__main__":
    main()
