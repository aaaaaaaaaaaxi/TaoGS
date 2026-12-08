#!/usr/bin/env python3
"""Which Gaussians are actually drawn on the magenta pixels?

Finds the magenta pixels of one rendered frame, takes the largest cluster of
them and reports every Gaussian that covers that region: its colour, its
opacity, its size and where it sits in the model.  This is the last link
between "the picture shows magenta" and "these specific Gaussians are the
reason".

    python magenta_probe.py --run output/lilang_870_880_white_fix3/run \\
        --render-dir output/lilang_870_880_white_fix3/render \\
        --frame 9 --camera 0 --top 12
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_channel_stats import load_ply_dc  # noqa: E402
from probe_gaussians import read_ply  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402

SH_C0 = 0.28209479177387814


def largest_cluster(mask):
    """Return the bounding box of the largest 4-connected cluster."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    cur = 0
    best = (0, None)
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or lab[y, x]:
                continue
            cur += 1
            stack = [(y, x)]
            lab[y, x] = cur
            pts = []
            while stack:
                cy, cx = stack.pop()
                pts.append((cy, cx))
                for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = cur
                        stack.append((ny, nx))
            if len(pts) > best[0]:
                arr = np.array(pts)
                best = (len(pts), (arr[:, 1].min(), arr[:, 0].min(),
                                   arr[:, 1].max() + 1, arr[:, 0].max() + 1))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--render-dir", required=True)
    ap.add_argument("--prepared", default=None)
    ap.add_argument("--frame", type=int, default=9)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--deep", type=int, default=40,
                    help="rendered green below this counts as deep magenta")
    args = ap.parse_args()

    render_dir = args.render_dir
    gt = np.asarray(Image.open(os.path.join(render_dir, "gt", "%d_%d.png" % (args.frame, args.camera))).convert("RGB"), np.float64)
    rd = np.asarray(Image.open(os.path.join(render_dir, "render", "%d_%d.png" % (args.frame, args.camera))).convert("RGB"), np.float64)

    fg = gt.min(axis=2) < 250
    bright = fg & (gt.min(axis=2) >= 170)
    deep = bright & (rd[:, :, 1] < args.deep) & (rd[:, :, 0] > 100) & (rd[:, :, 2] > 100)
    print("帧 %d 机位 %d: 亮布区 %d px, 其中深品红(G<%d) %d px (%.2f%%)"
          % (args.frame, args.camera, int(bright.sum()), args.deep,
             int(deep.sum()), 100.0 * deep.sum() / max(int(bright.sum()), 1)))
    if not deep.any():
        print("没有深品红像素")
        return

    n, box = largest_cluster(deep)
    x0, y0, x1, y1 = box
    print("最大品红团: %d px, 包围盒 x[%d..%d) y[%d..%d)" % (n, x0, x1, y0, y1))
    sub = rd[y0:y1, x0:x1].reshape(-1, 3)
    print("  团内渲染色中位 (%.0f, %.0f, %.0f)"
          % (np.median(sub[:, 0]), np.median(sub[:, 1]), np.median(sub[:, 2])))

    # which Gaussians cover that box?
    prepared = args.prepared or os.path.join(os.path.dirname(render_dir.rstrip("/")), "prepared", "image_white")
    cams = load_render_cameras(prepared)
    cam = cams[args.camera]
    ply = os.path.join(args.run, "appearance/ckt/point_cloud_%d.ply" % args.frame)
    d = read_ply(ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    u, v, z = project(xyz, cam)
    inb = np.isfinite(u) & np.isfinite(v) & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    idx = np.where(inb)[0]
    print("  覆盖该区域的点: %d / %d" % (len(idx), len(xyz)))

    dc = load_ply_dc(ply)
    rgb = dc * SH_C0 + 0.5
    scale = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1)).max(axis=1)
    op = 1.0 / (1.0 + np.exp(-d["opacity"])) if "opacity" in d else None

    # rank by how magenta they are and how opaque
    order = idx[np.argsort(-(rgb[idx, 0] - rgb[idx, 1]))] if len(idx) else idx
    print()
    print("  %-8s %-20s %-9s %-10s %-9s" % ("点idx", "渲染RGB", "opacity", "屏幕3σ(px)", "尺度"))
    for i in order[:args.top]:
        rad = float(scale[i]) * cam["fx"] / max(float(z[i]), 1e-6)
        opstr = "%.4f" % op[i] if op is not None else "-"
        print("  %-8d (%6.3f,%6.3f,%6.3f) %9s %10.1f %9.5f"
              % (i, rgb[i, 0], rgb[i, 1], rgb[i, 2], opstr, rad, scale[i]))
    if len(idx):
        print()
        print("  覆盖点的颜色中位: R %.3f  G %.3f  B %.3f   (绿<=0.0105 的占比 %.1f%%)"
              % (np.median(rgb[idx, 0]), np.median(rgb[idx, 1]), np.median(rgb[idx, 2]),
                 100.0 * float((rgb[idx, 1] <= 0.0105).mean())))
        print("  覆盖点的尺度中位 %.5f   全模型尺度中位 %.5f"
              % (float(np.median(scale[idx])), float(np.median(scale))))


if __name__ == "__main__":
    main()
