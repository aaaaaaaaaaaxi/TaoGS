#!/usr/bin/env python3
"""Compare the artefact populations of two runs on the same frames.

    usage: run_vs_run.py --run label:run_root:prepared_dir [--run ...] \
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


def magenta_mask(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 0.55) & (b > 0.45) & (g < 0.45) & (g < r - 0.25) & (g < b - 0.25)


def run_report(label, root, prepared, frames):
    cam = load_render_cameras(prepared, stage=2)[1]
    print("=== %s ===" % label)
    for f in frames:
        rpath = os.path.join(root, "render", "render", "%d_1.png" % f)
        gpath = os.path.join(root, "render", "gt", "%d_1.png" % f)
        if not os.path.exists(rpath):
            print("  frame %d: no render" % f)
            continue
        rend = np.asarray(Image.open(rpath).convert("RGB"), np.float64) / 255.0
        gt = np.asarray(Image.open(gpath).convert("RGB"), np.float64) / 255.0
        mr, mg = magenta_mask(rend), magenta_mask(gt)
        extra = int((mr & ~mg).sum())
        diff = np.abs(rend - gt).max(axis=2) * 255.0
        psnr = 10 * np.log10(1.0 / max(np.mean((rend - gt) ** 2), 1e-12))

        apty = os.path.join(root, "run", "appearance", "ckt", "point_cloud_%d.ply" % f)
        line = ("  frame %2d  PSNR %.2f  magenta(render-only) %6d  pixels>24 %7d"
                % (f, psnr, extra, int((diff > 24).sum())))
        if os.path.exists(apty):
            d = read_ply(apty)
            xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
            scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
            opa = sigmoid(d["opacity"])
            dc = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
            rgb = np.clip(dc * 0.28209479177387814 + 0.5, 0, 1)
            u, v, z = project(xyz, cam)
            rad = 3.0 * scl.max(axis=1) * cam["fx"] / np.maximum(z, 1e-6)
            h, w = gt.shape[0], gt.shape[1]
            ui = np.clip(np.round(u).astype(int), 0, w - 1)
            vi = np.clip(np.round(v).astype(int), 0, h - 1)
            valid = np.isfinite(u) & np.isfinite(v) & (z > 1e-6) & \
                (u >= 0) & (u < w) & (v >= 0) & (v < h)
            bgmask = gt.min(axis=2) > 250 / 255.0
            onbg = valid & bgmask[vi, ui] & (opa > 0.05)
            sat = rgb.max(axis=1) - rgb.min(axis=1)
            mag = valid & (rgb[:, 1] < rgb[:, 0] - 0.10) & (rgb[:, 1] < rgb[:, 2] - 0.10) \
                & (rgb[:, 0] > 0.3) & (rgb[:, 2] > 0.15)
            line += ("\n              appearance pts %7d | bg-floaters %6d (%4.1f%%) | "
                     "saturated %5d | magenta-like %6d (%4.1f%%) | r>40px %5d" %
                     (len(xyz), int(onbg.sum()), 100.0 * onbg.sum() / max(valid.sum(), 1),
                      int((onbg & (sat > 0.3)).sum()),
                      int(mag.sum()), 100.0 * mag.sum() / len(xyz),
                      int((valid & (rad > 40)).sum())))
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label:run_root:prepared_dir")
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 9])
    args = ap.parse_args()
    for spec in args.run:
        label, root, prepared = spec.split(":", 2)
        run_report(label, root, prepared, args.frames)


if __name__ == "__main__":
    main()
