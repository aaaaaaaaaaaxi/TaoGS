#!/usr/bin/env python3
"""Explain a rendered artefact by projecting the frame's Gaussians into the
camera that produced it.

For every probe region (a rectangle in image space) the script reports how
many Gaussians project into it, what their colours are, how many of their
channels are clamped at zero, their opacity and their scale.  That turns a
visual artefact ("black blobs next to the head", "the face is a featureless
blob") into a statement about specific Gaussian attributes.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, load_camera, project, sigmoid  # noqa: E402

SH_C0 = 0.28209479177387814


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--camera-id", type=int, required=True)
    ap.add_argument("--fx", type=float, required=True)
    ap.add_argument("--fy", type=float, required=True)
    ap.add_argument("--cx", type=float, default=960.0)
    ap.add_argument("--cy", type=float, default=540.0)
    ap.add_argument("--render", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--region", action="append", required=True,
                    metavar="NAME=x0,y0,x1,y1")
    ap.add_argument("--dump", default=None, help="csv of the region statistics")
    args = ap.parse_args()

    cam = load_camera(args.cameras, args.camera_id)
    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1) * SH_C0 + 0.5
    opa = sigmoid(d["opacity"]) if "opacity" in d else np.ones(len(xyz))
    if all(k in d for k in ("scale_0", "scale_1", "scale_2")):
        scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    elif "scale_0" in d:
        scl = np.exp(d["scale_0"])[:, None]
    else:
        scl = np.zeros((len(xyz), 1))
    sclmax = scl.max(axis=1)

    u, v, z = project(xyz, cam, args.fx, args.fy, args.cx, args.cy)
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)

    gt = np.asarray(Image.open(args.gt).convert("RGB"), np.float64)
    re = np.asarray(Image.open(args.render).convert("RGB"), np.float64)
    H, W = gt.shape[:2]

    print("ply=%s  points=%d" % (args.ply, len(xyz)))
    print("opaque(alpha>=0.99) 占比 %.2f%%   尺度中位数 %.5f  最大 %.5f" %
          (100.0 * (opa >= 0.99).mean(), np.median(sclmax), sclmax.max()))
    print()
    rows = []
    for spec in args.region:
        name, _, box = spec.partition("=")
        x0, y0, x1, y1 = [int(t) for t in box.split(",")]
        sel = (ui >= x0) & (ui < x1) & (vi >= y0) & (vi < y1)
        sel &= np.isfinite(u) & np.isfinite(v)
        if sel.sum() == 0:
            print("== %-14s (%d,%d)-(%d,%d)  没有高斯投影进来" % (name, x0, y0, x1, y1))
            continue
        c = rgb[sel]
        clamped = (c <= 0)
        gtpx = gt[y0:y1, x0:x1].reshape(-1, 3)
        repx = re[y0:y1, x0:x1].reshape(-1, 3)
        print("== %-14s (%d,%d)-(%d,%d)  高斯数 %d" % (name, x0, y0, x1, y1, int(sel.sum())))
        print("   颜色均值   R %6.1f G %6.1f B %6.1f   (标准差 R %.1f G %.1f B %.1f)" %
              (c[:, 0].mean(), c[:, 1].mean(), c[:, 2].mean(),
               c[:, 0].std(), c[:, 1].std(), c[:, 2].std()))
        print("   通道钳位<=0  R %5.1f%%  G %5.1f%%  B %5.1f%%   三通道全钳位 %5.1f%%" %
              (100 * clamped[:, 0].mean(), 100 * clamped[:, 1].mean(),
               100 * clamped[:, 2].mean(), 100 * clamped.all(axis=1).mean()))
        print("   距下钳位边界 |f_dc*SH_C0+0.5| < 0.01 的比例 %.1f%%" %
              (100 * (np.abs(c) < 0.01).all(axis=1).mean()))
        print("   opacity    均值 %.4f  >=0.99 的比例 %.1f%%" %
              (opa[sel].mean(), 100 * (opa[sel] >= 0.99).mean()))
        print("   最大尺度    中位数 %.5f  90%% 分位 %.5f  最大 %.5f" %
              (np.median(sclmax[sel]), np.percentile(sclmax[sel], 90), sclmax[sel].max()))
        print("   该区域 GT 均值  R %6.1f G %6.1f B %6.1f | RENDER 均值  R %6.1f G %6.1f B %6.1f" %
              (gtpx[:, 0].mean(), gtpx[:, 1].mean(), gtpx[:, 2].mean(),
               repx[:, 0].mean(), repx[:, 1].mean(), repx[:, 2].mean()))
        rows.append((name, int(sel.sum()), c[:, 1].mean(), 100 * clamped[:, 1].mean(),
                     100 * clamped.all(axis=1).mean(), opa[sel].mean(),
                     np.median(sclmax[sel]), sclmax[sel].max()))

    if args.dump:
        with open(args.dump, "w") as fh:
            fh.write("region,n,mean_G,pct_G_clamped,pct_all_clamped,mean_opacity,"
                     "median_scale,max_scale\n")
            for r in rows:
                fh.write("%s,%d,%.2f,%.2f,%.2f,%.4f,%.6f,%.6f\n" % r)
        print("\nwrote %s" % args.dump)


if __name__ == "__main__":
    main()
