#!/usr/bin/env python3
"""Side-by-side crop of the densest magenta region across several runs.

Every run is assumed to share the same canvas, so the same window can be cut
from all of them.  The window is chosen from the run with the most magenta,
which makes the comparison show what the fix removed rather than a random
crop.

Usage:
  python dcfix_zoom.py --frame 0 --camera 3 \
      --run "A=output/run_a/render" --run "B=output/run_b/render" \
      --out output/diagnostics/magenta_frame0_cam3.png
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

MAGENTA_R = 90
MAGENTA_B = 90
MAGENTA_G = 40


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float64)


def magenta_mask(img):
    return ((img[:, :, 0] > MAGENTA_R) & (img[:, :, 2] > MAGENTA_B)
            & (img[:, :, 1] < MAGENTA_G))


def densest(mag, k=96, step=16):
    """Top-left corner of the k x k window with the most magenta pixels."""
    mg = mag.astype(np.float32)
    integ = np.cumsum(np.cumsum(mg, 0), 1)
    integ = np.pad(integ, ((1, 0), (1, 0)))
    best, bs = (0, 0), -1.0
    for y in range(0, max(mag.shape[0] - k, 1), step):
        for x in range(0, max(mag.shape[1] - k, 1), step):
            s = integ[y + k, x + k] - integ[y, x + k] - integ[y + k, x] + integ[y, x]
            if s > bs:
                bs, best = s, (x, y)
    return best, bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--camera", type=int, default=3)
    ap.add_argument("--window", type=int, default=96)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, _, d = spec.partition("=")
        gt = os.path.join(d, "gt", "%d_%d.png" % (args.frame, args.camera))
        rd = os.path.join(d, "render", "%d_%d.png" % (args.frame, args.camera))
        if not (os.path.exists(gt) and os.path.exists(rd)):
            raise SystemExit("missing render for %s" % spec)
        g, r = load(gt), load(rd)
        runs.append((label, g, r))
        print("%-22s magenta=%d  size=%dx%d" %
              (label, int(magenta_mask(r).sum()), r.shape[1], r.shape[0]))

    shapes = {(r.shape[1], r.shape[0]) for _, _, r in runs}
    if len(shapes) != 1:
        raise SystemExit("runs do not share a canvas: %s" % shapes)

    # the window is taken from the run with the most magenta
    counts = [int(magenta_mask(r).sum()) for _, _, r in runs]
    ref = int(np.argmax(counts))
    (x0, y0), _ = densest(magenta_mask(runs[ref][2]), args.window)
    k = args.window
    print("frame %d cam %d  window x=%d y=%d  (reference run: %s)" %
          (args.frame, args.camera, x0, y0, runs[ref][0]))

    panels = []
    for label, g, r in runs:
        panels.append(("%s  GT" % label,
                       Image.fromarray(g.astype(np.uint8)).crop((x0, y0, x0 + k, y0 + k))))
        panels.append(("%s  render" % label,
                       Image.fromarray(r.astype(np.uint8)).crop((x0, y0, x0 + k, y0 + k))))
    zoom = 192
    W = zoom + 220
    H = sum(zoom + 26 for _ in panels)
    sheet = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(sheet)
    y = 0
    for title, im in panels:
        dr.text((4, y + 6), title, fill="black")
        sheet.paste(im.resize((zoom, zoom), Image.NEAREST), (220, y + 24))
        y += zoom + 26

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sheet.save(args.out)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
