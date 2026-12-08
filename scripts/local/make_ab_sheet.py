#!/usr/bin/env python3
"""Three-column A/B sheet: ground truth | control | treat.

Used to show, for one frame and camera, what the ``--sanitize_new_points``
flag changes in the rendered result.  The magenta overlay on the right marks
the pixels where the render turned a near-white ground-truth pixel into a
magenta one, which is the signature of the collapsed green channel.
"""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def magenta_mask(gt, render):
    gt = np.asarray(gt, dtype=np.float64)
    render = np.asarray(render, dtype=np.float64)
    foreground = gt.min(axis=2) < 250
    return foreground & (render[:, :, 0] > 120) & (render[:, :, 2] > 120) & \
        (render[:, :, 1] < gt[:, :, 1] - 30)


def tint(image, mask, color=(255, 0, 255)):
    out = np.array(image).copy()
    out[mask] = (0.35 * out[mask] + 0.65 * np.array(color)).astype(np.uint8)
    return Image.fromarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True, help="control render dir (has gt/ and render/)")
    ap.add_argument("--treat", required=True, help="treat render dir")
    ap.add_argument("--pairs", required=True,
                    help="comma separated frame:camera pairs, e.g. 0:3,0:0")
    ap.add_argument("--out", required=True, help="output png path")
    ap.add_argument("--thumb-w", type=int, default=560)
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
        gt_img = Image.open(control / "gt" / name).convert("RGB")
        c_img = Image.open(control / "render" / name).convert("RGB")
        t_img = Image.open(treat / "render" / name).convert("RGB")
        mask_c = magenta_mask(gt_img, c_img)
        mask_t = magenta_mask(gt_img, t_img)

        h = int(gt_img.height * args.thumb_w / gt_img.width)
        gt_s = gt_img.resize((args.thumb_w, h), Image.LANCZOS)
        c_s = tint(c_img, mask_c).resize((args.thumb_w, h), Image.LANCZOS)
        t_s = tint(t_img, mask_t).resize((args.thumb_w, h), Image.LANCZOS)

        row = Image.new("RGB", (args.thumb_w * 3 + 16, h + 26), (255, 255, 255))
        row.paste(gt_s, (0, 0))
        row.paste(c_s, (args.thumb_w + 8, 0))
        row.paste(t_s, (args.thumb_w * 2 + 16, 0))
        d = ImageDraw.Draw(row)
        d.text((6, 6), "GT", fill=(20, 20, 20))
        d.text((args.thumb_w + 14, 6), "control", fill=(20, 20, 20))
        d.text((args.thumb_w * 2 + 22, 6), "treat (sanitize)", fill=(20, 20, 20))
        d.text((6, h + 6),
               "frame %d camera %d   magenta px: control %d (%.2f%% of fg)  treat %d (%.2f%%)" %
               (frame, camera, int(mask_c.sum()),
                mask_c.sum() / max((np.asarray(gt_img).min(axis=2) < 250).sum(), 1) * 100,
                int(mask_t.sum()),
                mask_t.sum() / max((np.asarray(gt_img).min(axis=2) < 250).sum(), 1) * 100),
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
