#!/usr/bin/env python3
"""Overview sheet: every frame of one camera, one row per run.

Each cell is the full rendered frame scaled down, annotated with the number of
magenta pixels in it.  The rows share the canvas size, so the comparison is
direct.

Usage:
  python dcfix_strip.py --camera 3 --frames 10 \
      --run "no-fix=output/run_a/render" --run "dc-fix=output/run_b/render" \
      --out output/diagnostics/strip_cam3.png
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw


def magenta_mask(img):
    return ((img[:, :, 0] > 90) & (img[:, :, 2] > 90) & (img[:, :, 1] < 40))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    ap.add_argument("--camera", type=int, default=3)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cell-width", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, _, d = spec.partition("=")
        runs.append((label, d))

    cell_w = args.cell_width
    cell_h = int(round(cell_w * 1500 / 2048))
    pad = 4
    label_w = 150
    head_h = 22
    rows = len(runs)
    W = label_w + args.frames * (cell_w + pad)
    H = head_h + rows * (cell_h + 26)

    sheet = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(sheet)
    for f in range(args.frames):
        dr.text((label_w + f * (cell_w + pad) + 4, 6), "frame %d" % f, fill="black")

    for r, (label, d) in enumerate(runs):
        y = head_h + r * (cell_h + 26)
        dr.text((6, y + cell_h // 2 - 6), label, fill="black")
        for f in range(args.frames):
            p = os.path.join(d, "render", "%d_%d.png" % (f, args.camera))
            if not os.path.exists(p):
                continue
            im = Image.open(p).convert("RGB")
            a = np.asarray(im)
            n = int(magenta_mask(a).sum())
            sheet.paste(im.resize((cell_w, cell_h), Image.LANCZOS),
                        (label_w + f * (cell_w + pad), y))
            dr.text((label_w + f * (cell_w + pad) + 4, y + cell_h + 4),
                    "mag %d" % n, fill="black")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sheet.save(args.out)
    print("wrote %s (%dx%d)" % (args.out, W, H))


if __name__ == "__main__":
    main()
