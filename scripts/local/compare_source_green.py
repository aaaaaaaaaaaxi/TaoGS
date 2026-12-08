#!/usr/bin/env python3
"""Compare the green channel of the *source* images of two sequences.

The frame-0 collapse is triggered by the source pixels, not by the code: the
EDGS seeds take the colour of the source pixel, and a pixel whose green
channel is exactly zero starts exactly on the rasteriser's clamp boundary,
where the backward pass hands the channel a zero gradient.

This script measures that property on the prepared white-background images of
two sequences with the same convention, so the sequences can be compared
directly:

    python compare_source_green.py \\
        --seq "lilang=output/lilang_870_880_white_fix2/prepared/image_white" \\
        --seq "magic2=output/taogs_magic2/prepared/image_white" \\
        --frames 0 --cameras 0 1 2 3
"""
import argparse
import os

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", action="append", required=True,
                    metavar="LABEL=ROOT",
                    help="prepared image_white directory")
    ap.add_argument("--frames", type=int, nargs="+", default=[0])
    ap.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--step", type=int, default=4, help="pixel subsampling")
    args = ap.parse_args()

    for spec in args.seq:
        label, root = spec.split("=")
        print("=" * 104)
        print("%s   (%s)" % (label, root))
        print("=" * 104)
        print("%-7s %-7s %8s %8s | %8s %8s %8s | %8s %8s" % (
            "frame", "cam", "前景%", "绿中位", "G==0", "G<=2", "G<=8",
            "红主导%", "绿<=2中红%"))
        for frame in args.frames:
            fdir = os.path.join(root, str(frame))
            if not os.path.isdir(fdir):
                continue
            for cam in args.cameras:
                path = os.path.join(fdir, "%d.png" % cam)
                if not os.path.exists(path):
                    # some sequences zero-pad the camera index
                    path = os.path.join(fdir, "%02d.png" % cam)
                if not os.path.exists(path):
                    continue
                im = np.asarray(Image.open(path).convert("RGB"), np.int32)[::args.step, ::args.step]
                fg = im.min(axis=2) < 250
                n = int(fg.sum())
                if n == 0:
                    continue
                p = im[fg]
                g = p[:, 1]
                red_dom = (p[:, 0] > p[:, 1] + 30) & (p[:, 0] > p[:, 2] + 30)
                g_low = g <= 2
                # of the pixels with a near-zero green, how many are red cloth
                red_share = (red_dom[g_low].mean() * 100) if g_low.any() else 0.0
                print("%-7d %-7d %7.1f%% %8.0f | %7.2f%% %7.2f%% %7.2f%% | %7.1f%% %7.1f%%" % (
                    frame, cam, 100.0 * n / (im.shape[0] * im.shape[1]),
                    float(np.median(g)),
                    100.0 * float((g == 0).mean()),
                    100.0 * float((g <= 2).mean()),
                    100.0 * float((g <= 8).mean()),
                    100.0 * float(red_dom.mean()),
                    red_share))
        print()


if __name__ == "__main__":
    main()
