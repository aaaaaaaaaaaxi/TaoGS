#!/usr/bin/env python3
"""Comparison sheet for two TaoGS runs that use different frame geometry.

The stretched run fills the whole canvas, the letterboxed run pads the sides
with white, so a single ground truth cannot be used for both of them.  This
script therefore always pairs a render with the ground truth of its own run.

Two layouts are available:

``full``  - one row per (frame, camera): GT | render for each of the two runs,
            with the pixels that turned magenta tinted and the per-run PSNR
            and magenta share in the caption.
``head``  - one row per (frame, camera): a magnified crop of the head region
            of each run, again paired with its own ground truth.  The head
            region is derived from the foreground bounding box of that run's
            ground truth, so the crop follows the subject even though the two
            runs frame it differently.

Usage:
  python make_geo_compare_sheet.py --control DIR --treat DIR \
      --control-label "拉伸" --treat-label "等比+native" \
      --pairs 0:3,0:0 --mode head --out sheet.png
"""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def psnr(a, b):
    mse = ((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0


def foreground(gt):
    return np.asarray(gt).min(axis=2) < 250


def magenta_mask(gt, render):
    g = np.asarray(gt, dtype=np.float64)
    r = np.asarray(render, dtype=np.float64)
    return foreground(gt) & (r[:, :, 1] < g[:, :, 1] - 30)


def tint(image, mask, color=(255, 0, 255)):
    out = np.array(image).copy()
    out[mask] = (0.4 * out[mask] + 0.6 * np.array(color)).astype(np.uint8)
    return Image.fromarray(out)


def head_box(gt):
    """Bounding box of the head: top half of the foreground box, centred."""
    fg = foreground(gt)
    ys, xs = np.nonzero(fg)
    if len(ys) == 0:
        w, h = gt.size
        return (w // 2 - 120, 0, w // 2 + 120, 240)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cx = (x0 + x1) // 2
    half = max((x1 - x0) // 5, 60)
    top = y0
    bot = min(y0 + max((y1 - y0) // 2, 120), gt.height)
    return (max(cx - half, 0), max(top, 0),
            min(cx + half, gt.width), min(bot, gt.height))


def crop_zoom(img, box, size):
    return img.crop(box).resize((size, size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--treat", required=True)
    ap.add_argument("--control-label", default="control")
    ap.add_argument("--treat-label", default="treat")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--mode", choices=("full", "head"), default="full")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thumb-w", type=int, default=440)
    ap.add_argument("--zoom", type=int, default=440)
    args = ap.parse_args()

    control = Path(args.control)
    treat = Path(args.treat)
    pairs = []
    for item in args.pairs.split(","):
        frame, camera = item.split(":")
        pairs.append((int(frame), int(camera)))

    rows = []
    for frame, camera in pairs:
        name = "%d_%d.png" % (frame, camera)
        c_gt = Image.open(control / "gt" / name).convert("RGB")
        c_re = Image.open(control / "render" / name).convert("RGB")
        t_gt = Image.open(treat / "gt" / name).convert("RGB")
        t_re = Image.open(treat / "render" / name).convert("RGB")

        def stats(gt, re):
            fg = foreground(gt)
            cloth = fg & (np.asarray(gt, np.float64).min(axis=2) >= 170)
            mag = magenta_mask(gt, re)
            share = (mag.sum() / cloth.sum() * 100) if cloth.any() else 0.0
            return psnr(gt, re), int(mag.sum()), share, fg.sum()

        c_p, c_n, c_s, c_f = stats(c_gt, c_re)
        t_p, t_n, t_s, t_f = stats(t_gt, t_re)

        if args.mode == "full":
            w = args.thumb_w
            h = int(c_gt.height * w / c_gt.width)
            panels = [
                (c_gt, "GT"),
                (tint(c_re, magenta_mask(c_gt, c_re)), "RENDER"),
                (t_gt, "GT"),
                (tint(t_re, magenta_mask(t_gt, t_re)), "RENDER"),
            ]
            row = Image.new("RGB", (w * 4 + 24, h + 46), (255, 255, 255))
            for i, (img, _cap) in enumerate(panels):
                row.paste(img.resize((w, h), Image.LANCZOS), (i * (w + 8), 0))
        else:
            size = args.zoom
            cb, tb = head_box(c_gt), head_box(t_gt)
            panels = [
                crop_zoom(c_gt, cb, size),
                crop_zoom(tint(c_re, magenta_mask(c_gt, c_re)), cb, size),
                crop_zoom(t_gt, tb, size),
                crop_zoom(tint(t_re, magenta_mask(t_gt, t_re)), tb, size),
            ]
            row = Image.new("RGB", (size * 4 + 24, size + 46), (255, 255, 255))
            for i, img in enumerate(panels):
                row.paste(img, (i * (size + 8), 0))

        d = ImageDraw.Draw(row)
        w = args.thumb_w if args.mode == "full" else args.zoom
        d.text((6, 6), "GT", fill=(20, 20, 20))
        d.text((w + 14, 6), "RENDER", fill=(20, 20, 20))
        d.text((w * 2 + 22, 6), "GT", fill=(20, 20, 20))
        d.text((w * 3 + 30, 6), "RENDER", fill=(20, 20, 20))
        d.text((6, w + 4), "%s: %s" % (args.control_label, args.treat_label),
               fill=(60, 60, 60))
        d.text((6, w + 18),
               "frame %d cam %d | %s PSNR %.2f dB, 品红 %d px (%.1f%% of 亮布) | "
               "%s PSNR %.2f dB, 品红 %d px (%.1f%% of 亮布)" %
               (frame, camera, args.control_label, c_p, c_n, c_s,
                args.treat_label, t_p, t_n, t_s),
               fill=(180, 0, 0))
        rows.append(row)

    W = max(r.width for r in rows)
    H = sum(r.height for r in rows)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sheet.save(args.out)
    print("wrote %s  (%dx%d)" % (args.out, W, H))


if __name__ == "__main__":
    main()
