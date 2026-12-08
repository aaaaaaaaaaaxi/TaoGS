#!/usr/bin/env python3
"""Decompose the whole-canvas PSNR of a render into foreground and background.

A letterboxed run pads the canvas with white, so a large share of its pixels
are padding that is white in the ground truth and in the render.  Those pixels
contribute almost no error and therefore lift the whole-canvas PSNR without
the subject being reproduced any better.  This script reports the pooled MSE
of the foreground and of the background separately and the counterfactual
whole-canvas PSNR the letterboxed run would reach if its foreground error
matched the stretched run.
"""
import argparse
import os

import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float64)


def psnr(mse):
    return 10 * np.log10(255.0 ** 2 / mse)


def collect(render_dir, frames, cameras, pad_left=None, pad_right=None):
    fg_se = fg_n = bg_se = bg_n = 0.0
    fg_n = 0
    pad_se = pad_n = 0.0
    total = 0
    for frame in frames:
        for camera in cameras:
            name = "%d_%d.png" % (frame, camera)
            g = load(os.path.join(render_dir, "gt", name))
            r = load(os.path.join(render_dir, "render", name))
            se = ((g - r) ** 2).mean(axis=2)
            fg = g.min(axis=2) < 250
            total += se.size
            fg_se += float(se[fg].sum())
            fg_n += int(fg.sum())
            bg_se += float(se[~fg].sum())
            bg_n += int((~fg).sum())
            if pad_left is not None:
                pad = np.zeros(fg.shape, bool)
                pad[:, :pad_left] = True
                pad[:, pad_right:] = True
                pad_se += float(se[pad].sum())
                pad_n += int(pad.sum())
    return {
        "fg_mse": fg_se / max(fg_n, 1), "fg_n": fg_n,
        "bg_mse": bg_se / max(bg_n, 1), "bg_n": bg_n,
        "pad_mse": pad_se / max(pad_n, 1), "pad_n": pad_n,
        "total": total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=RENDER_DIR")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cameras", type=int, default=4)
    ap.add_argument("--pad-left", type=int, default=None)
    ap.add_argument("--pad-right", type=int, default=None)
    args = ap.parse_args()

    frames = range(args.frames)
    cameras = range(args.cameras)
    stats = {}
    for spec in args.run:
        label, _, render_dir = spec.partition("=")
        stats[label] = collect(render_dir, frames, cameras,
                                args.pad_left, args.pad_right)
        s = stats[label]
        print("== %s" % label)
        print("   前景   MSE %8.1f  PSNR %7.3f dB  (%d px, %.1f%% 画布)" %
              (s["fg_mse"], psnr(s["fg_mse"]), s["fg_n"],
               100.0 * s["fg_n"] / s["total"]))
        print("   非前景 MSE %8.1f  PSNR %7.3f dB  (%d px)" %
              (s["bg_mse"], psnr(s["bg_mse"]), s["bg_n"]))
        if s["pad_n"]:
            print("   letterbox 白边 MSE %4.1f  PSNR %7.3f dB  (%d px, %.1f%% 画布)" %
                  (s["pad_mse"], psnr(s["pad_mse"]), s["pad_n"],
                   100.0 * s["pad_n"] / s["total"]))
        s["whole"] = (s["fg_mse"] * s["fg_n"] + s["bg_mse"] * s["bg_n"]) / s["total"]
        print("   全画布 PSNR %.3f dB" % psnr(s["whole"]))
        print()

    labels = list(stats)
    if len(labels) == 2:
        a, b = stats[labels[0]], stats[labels[1]]
        # What would b reach if its foreground error matched a's?  That
        # isolates the padding bonus from the subject quality.
        cf = (a["fg_mse"] * b["fg_n"] + b["bg_mse"] * b["bg_n"]) / b["total"]
        print("人物本体 (前景) PSNR: %s %.3f dB   vs   %s %.3f dB   -> %+.3f dB" %
              (labels[0], psnr(a["fg_mse"]), labels[1], psnr(b["fg_mse"]),
               psnr(b["fg_mse"]) - psnr(a["fg_mse"])))
        print()
        print("反事实: %s 若前景误差达到 %s 的水平, 全画布 PSNR = %.3f dB (实际 %.3f, 差 %+.3f)" %
              (labels[1], labels[0], psnr(cf), psnr(b["whole"]),
               psnr(cf) - psnr(b["whole"])))
        print("=> 人物本体误差的差异, 对整体 PSNR 的影响 = %+.3f dB" %
              (psnr(cf) - psnr(b["whole"])))
        print("=> 白边占 %.1f%% 画布, 是整体 PSNR 被抬高的主要来源" %
              (100.0 * b["pad_n"] / b["total"]))


if __name__ == "__main__":
    main()
