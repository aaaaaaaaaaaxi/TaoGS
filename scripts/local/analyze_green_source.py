"""Where does the green channel of the lilang source data sit, and why?

The frame-0 collapse analysis found that the *source* frames already push the
green channel onto the 3DGS clamp boundary: ``RGB = 0.5 + SH_C0 * f_dc`` hits
zero at ``f_dc = -0.5 / SH_C0 = -1.772453850905516``.  This script breaks the
foreground pixels down by material (red cloth / white fabric / skin / dark) and
reports, for every bucket, how close the green channel already is to that
boundary.

It answers two questions:
  1. is the near-zero green a property of the *red* clothing, or is it spread
     over the whole subject?
  2. is the green of the *white* sleeve already at the boundary in the source
     (data problem) or is it healthy (so the magenta must come from the
     reconstruction instead)?
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

SH_C0 = 0.28209479177387814
RGB2SH_0 = -0.5 / SH_C0  # -1.772453850905516, green/rgb == 0


def f_dc(rgb255):
    """RGB2SH of a 0..255 sample."""
    return (rgb255 / 255.0 - 0.5) / SH_C0


def classify(r, g, b):
    """Coarse material buckets from the raw RGB triple."""
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0.0)

    white = (mn >= 200) & (sat <= 0.10)
    red = (~white) & (r >= 60) & (sat >= 0.45) & (g <= 0.55 * r) & (b <= 0.70 * r)
    dark = mx <= 60
    skin = (~white) & (~red) & (~dark) & (r > g) & (g > b)
    other = ~(white | red | dark | skin)
    return white, red, dark, skin, other


def bucket_report(name, rgb, alpha_ok):
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    fg = alpha_ok
    n_fg = int(fg.sum())
    print("  前景像素 %d" % n_fg)
    if n_fg == 0:
        return
    white, red, dark, skin, other = classify(r, g, b)
    order = [("红衣/饱和红", red), ("白/亮布料", white), ("皮肤", skin),
             ("暗部", dark), ("其它", other)]
    print("  %-14s %7s %7s %8s %8s %9s %11s" %
          ("材质", "占比%", "G中位", "G<=2%", "G<=10%", "f_dc中位", "距边界"))
    for label, m in order:
        m = m & fg
        n = int(m.sum())
        if n == 0:
            continue
        gm = g[m]
        fd = f_dc(gm.astype(np.float64))
        print("  %-14s %6.2f%% %7d %8.2f%% %8.2f%% %9.4f %11.4f" %
              (label, 100.0 * n / n_fg, int(np.median(gm)),
               100.0 * float((gm <= 2).mean()), 100.0 * float((gm <= 10).mean()),
               float(np.median(fd)), float(np.median(fd) - RGB2SH_0)))

    # overall green budget of the whole foreground
    gf = g[fg]
    fdf = f_dc(gf.astype(np.float64))
    print("  %-14s %6.2f%% %7d %8.2f%% %8.2f%% %9.4f %11.4f" %
          ("[全部前景]", 100.0, int(np.median(gf)),
           100.0 * float((gf <= 2).mean()), 100.0 * float((gf <= 10).mean()),
           float(np.median(fdf)), float(np.median(fdf) - RGB2SH_0)))
    # how much of the "green <= 2" mass belongs to the red bucket
    low = fg & (g <= 2)
    if low.sum():
        print("  G<=2 的像素中，属于红衣的占 %.2f%%，属于白色 %.2f%%，皮肤 %.2f%%" %
              (100.0 * float((low & red).sum()) / low.sum(),
               100.0 * float((low & white).sum()) / low.sum(),
               100.0 * float((low & skin).sum()) / low.sum()))
    # exact-zero green vs near-zero
    print("  前景里 G 恰好 =0 的比例 %.2f%%，1<=G<=2 的比例 %.2f%%" %
          (100.0 * float((gf == 0).mean()), 100.0 * float(((gf >= 1) & (gf <= 2)).mean())))
    # what the extreme values look like
    for ch, cn in enumerate("RGB"):
        v = rgb[..., ch][fg].astype(np.float64)
        fdc = f_dc(v)
        print("  %s: 中位 %6.1f  f_dc中位 %8.4f  距边界 %8.4f  越界像素(<=0) %.2f%%" %
              (cn, np.median(v), np.median(fdc), np.median(fdc) - RGB2SH_0,
               100.0 * float((v <= 0).mean())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgba-root",
                    default="/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new")
    ap.add_argument("--frame", type=int, default=870)
    ap.add_argument("--cameras", type=int, nargs="+", default=[3, 0])
    ap.add_argument("--step", type=int, default=3, help="pixel subsampling")
    args = ap.parse_args()

    for cam in args.cameras:
        path = os.path.join(args.rgba_root, str(args.frame), "%02d.png" % cam)
        if not os.path.exists(path):
            print("missing", path)
            continue
        im = Image.open(path)
        print("== %s  (%s)" % (path, im.mode))
        a = np.asarray(im)
        s = args.step
        if a.ndim == 3 and a.shape[2] == 4:
            alpha_ok = a[::s, ::s, 3] > 8
            rgb = a[::s, ::s, :3]
        else:
            rgb = a[::s, ::s, :3]
            alpha_ok = np.any(rgb < 250, axis=2)
        bucket_report("cam%d" % cam, rgb, alpha_ok)
        print()


if __name__ == "__main__":
    sys.exit(main())
