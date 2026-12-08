#!/usr/bin/env python3
"""Final comparison table for the lilang 870-880 experiments.

Rows are runs of the same pipeline over the same source content, differing in
how the sequence was preprocessed.  The noise band comes from two runs that
share a bit-identical EDGS initialization and therefore differ only by the
unseeded randomness of the training loop (shuffled camera order, random
densification); it bounds how large a difference has to be to mean anything.
"""
import argparse
import os
import subprocess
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
    union = (fa | fb).sum()
    return (fa & fb).sum() / union if union else 0.0


def clamp_rate(run_dir, rel):
    path = os.path.join(run_dir, rel)
    if not os.path.exists(path):
        return None
    rgb = load_ply_dc(path) * SH_C0 + 0.5
    return (rgb <= 0).mean(axis=0) * 100.0, rgb[:, 1].mean()


def render_stats(render_dir, frames, cameras):
    per_cam = {}
    cloth = []
    for frame in frames:
        for camera in cameras:
            g = os.path.join(render_dir, "gt", "%d_%d.png" % (frame, camera))
            r = os.path.join(render_dir, "render", "%d_%d.png" % (frame, camera))
            if not (os.path.exists(g) and os.path.exists(r)):
                continue
            gi = Image.open(g).convert("RGB")
            ri = Image.open(r).convert("RGB")
            per_cam.setdefault(camera, []).append((psnr(gi, ri), iou(gi, ri)))
            ga = np.asarray(gi, np.float64)
            ra = np.asarray(ri, np.float64)
            fg = ga.min(axis=2) < 250
            bright = fg & (ga.min(axis=2) >= 170)
            if bright.any():
                cloth.append((float((bright & (ra[:, :, 1] < ga[:, :, 1] - 30)).sum()
                                    / bright.sum() * 100),
                              float((ra[:, :, 1] - ga[:, :, 1])[bright].mean())))
    return per_cam, cloth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR=RUN_DIR")
    ap.add_argument("--noise", action="append", required=True,
                    metavar="LABEL=RUN_DIR",
                    help="run used to estimate the run-to-run noise band")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=4)
    args = ap.parse_args()

    frames = range(args.frames)
    cameras = range(args.cameras)

    print("=" * 100)
    print("run-to-run 噪声带 (相同 EDGS 初始化, 仅训练随机性不同)")
    print("=" * 100)
    noise = []
    for spec in args.noise:
        label, _, root = spec.partition("=")
        stats = clamp_rate(root, "motion/track/ckt/point_cloud_0.ply")
        if stats:
            noise.append((label, stats[0][1], stats[1]))
    for label, g, mg in noise:
        print("  %-28s 运动帧0 绿通道钳位 %6.2f%%   平均绿 %.4f" % (label, g, mg))
    if len(noise) == 2:
        band = abs(noise[0][1] - noise[1][1])
        print("  => 绿通道钳位率的 run-to-run 噪声带 = ±%.2f pp" % (band / 2))

    print()
    print("=" * 100)
    print("各 run 对比")
    print("=" * 100)
    header = "%-30s %8s %8s %8s %10s %9s %10s %10s" % (
        "run", "cam0", "cam1", "cam2", "cam3", "总体PSNR", "总体IoU", "亮布料品红")
    print(header)
    for spec in args.run:
        label, render_dir, run_dir = spec.split("=")
        per_cam, cloth = render_stats(render_dir, frames, cameras)
        if not per_cam:
            print("%-30s  (无渲染产物)" % label)
            continue
        allp = [p for v in per_cam.values() for p, _ in v]
        alli = [i for v in per_cam.values() for _, i in v]
        cams = " ".join("%8.2f" % np.mean([p for p, _ in per_cam[c]])
                         for c in sorted(per_cam))
        mag = "%.1f%% (dG %+.0f)" % (np.mean([c[0] for c in cloth]),
                                    np.mean([c[1] for c in cloth])) if cloth else "-"
        print("%-30s %s %10.2f %8.2f%% %14s" % (
            label, cams, np.mean(allp), np.mean(alli) * 100, mag))

    print()
    print("=" * 100)
    print("模型内部绿通道钳位率 (运动帧0 / 外观帧0)")
    print("=" * 100)
    for spec in args.run:
        label, _render_dir, run_dir = spec.split("=")
        m = clamp_rate(run_dir, "motion/track/ckt/point_cloud_0.ply")
        a = clamp_rate(run_dir, "appearance/ckt/point_cloud_0.ply")
        line = "%-30s" % label
        if m:
            line += "  运动 R=%5.2f%% G=%5.2f%% B=%5.2f%%" % tuple(m[0])
        else:
            line += "  运动 (缺)"
        if a:
            line += "   外观 G=%5.2f%%" % a[0][1]
        print(line)


if __name__ == "__main__":
    main()
