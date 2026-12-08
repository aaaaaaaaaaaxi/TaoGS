#!/usr/bin/env python3
"""Side-by-side comparison of several TaoGS runs on the lilang sequence.

For every run it reports

  * PSNR and foreground IoU of the rendered frames against the ground truth,
  * the share of Gaussians whose green channel is clamped to zero in the
    motion and appearance frame-0 checkpoints (the signature of the collapsed
    green channel),
  * how much of the bright foreground fabric turns magenta in the render.

Usage:
  python compare_runs.py --run "label=render_dir=run_dir" ...
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402

SH_C0 = 0.28209479177387814


def psnr(a, b):
    mse = ((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0


def iou(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    fa, fb = a.min(axis=2) < 250, b.min(axis=2) < 250
    inter = (fa & fb).sum()
    union = (fa | fb).sum()
    return inter / union if union else 0.0


def clamp_stats(path):
    if not os.path.exists(path):
        return None
    rgb = load_ply_dc(path) * SH_C0 + 0.5
    return (rgb <= 0).mean(axis=0) * 100.0


def analyse(render_dir, frames, cameras):
    per_cam = {}
    cloth_stats = []
    for frame in frames:
        for camera in cameras:
            gt_path = os.path.join(render_dir, "gt", "%d_%d.png" % (frame, camera))
            re_path = os.path.join(render_dir, "render", "%d_%d.png" % (frame, camera))
            if not (os.path.exists(gt_path) and os.path.exists(re_path)):
                continue
            gt = Image.open(gt_path).convert("RGB")
            re = Image.open(re_path).convert("RGB")
            g = np.asarray(gt, np.float64)
            r = np.asarray(re, np.float64)
            per_cam.setdefault(camera, []).append((psnr(gt, re), iou(gt, re)))
            fg = g.min(axis=2) < 250
            cloth = fg & (g.min(axis=2) >= 170)
            if cloth.any():
                magenta = cloth & (r[:, :, 1] < g[:, :, 1] - 30)
                cloth_stats.append((magenta.sum() / cloth.sum() * 100,
                                    (r[:, :, 1] - g[:, :, 1])[cloth].mean()))
    return per_cam, cloth_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR=RUN_DIR")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=4)
    args = ap.parse_args()

    for spec in args.run:
        parts = spec.split("=")
        label, render_dir, run_dir = parts[0], parts[1], parts[2]
        frames = range(args.frames)
        cameras = range(args.cameras)
        per_cam, cloth = analyse(render_dir, frames, cameras)
        if not per_cam:
            print("== %s: 无渲染产物 (%s)" % (label, render_dir))
            continue
        all_p = [p for cam in per_cam.values() for p, _ in cam]
        all_i = [i for cam in per_cam.values() for _, i in cam]
        print("== %s" % label)
        print("   逐机位 PSNR/IoU: " + "  ".join(
            "cam%d %.2f dB/%.2f%%" % (c, np.mean([p for p, _ in v]),
                                      np.mean([i for _, i in v]) * 100)
            for c, v in sorted(per_cam.items())))
        print("   总体: PSNR %.2f dB   IoU %.2f%%" %
              (np.mean(all_p), np.mean(all_i) * 100))
        if cloth:
            print("   亮布料: 变品红 %.1f%%   绿通道平均偏移 %+.0f" %
                  (np.mean([c[0] for c in cloth]), np.mean([c[1] for c in cloth])))
        for stage, rel in (("motion  ", "motion/track/ckt/point_cloud_0.ply"),
                           ("appearance", "appearance/ckt/point_cloud_0.ply")):
            stats = clamp_stats(os.path.join(run_dir, rel))
            if stats is not None:
                print("   %s 帧0 绿通道钳位 %.2f%%  (R %.2f%%, B %.2f%%)" %
                      (stage, stats[1], stats[0], stats[2]))
        print()


if __name__ == "__main__":
    main()
