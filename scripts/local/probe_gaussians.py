#!/usr/bin/env python3
"""Project a TaoGS point cloud into a camera and report what lands where.

Used to answer "why does the render look like this": the Gaussians that are
responsible for a visible artefact can be located by projecting the frame-0
checkpoint into the camera that produced the artefact and then reporting the
colour / opacity / scale of exactly those Gaussians.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

SH_C0 = 0.28209479177387814


def read_ply(path):
    """Read a binary_little_endian PLY into a dict of 1-D arrays."""
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            chunk = fh.readline()
            if not chunk:
                raise ValueError("bad PLY header: %s" % path)
            header += chunk
        text = header.decode("ascii", errors="replace")
        if "binary_little_endian" not in text:
            raise ValueError("only binary_little_endian supported")
        n_vertex = 0
        props = []
        in_vertex = False
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("element"):
                in_vertex = line.startswith("element vertex")
                if in_vertex:
                    n_vertex = int(line.split()[-1])
            elif line.startswith("property") and in_vertex:
                parts = line.split()
                props.append((parts[-1], parts[1]))
        dtype = np.dtype([(n, "<f4") for n, _t in props])
        buf = np.frombuffer(fh.read(n_vertex * dtype.itemsize), dtype=dtype,
                            count=n_vertex)
    return {n: np.asarray(buf[n], np.float64) for n, _t in props}


def load_camera(cameras_json, cam_id):
    cams = json.load(open(cameras_json))
    c = cams[cam_id]
    R = np.array(c["rotation"], np.float64)      # world -> camera
    C = np.array(c["position"], np.float64)      # camera centre in world
    return {
        "R": R, "C": C,
        "fx": float(c["fx"]), "fy": float(c["fy"]),
        "width": int(c["width"]), "height": int(c["height"]),
        "img_name": c.get("img_name"),
    }


def project(xyz, cam, fx=None, fy=None, cx=None, cy=None):
    fx = cam["fx"] if fx is None else fx
    fy = cam["fy"] if fy is None else fy
    cx = cam["width"] / 2.0 if cx is None else cx
    cy = cam["height"] / 2.0 if cy is None else cy
    p = (xyz - cam["C"]) @ cam["R"].T
    z = p[:, 2]
    ok = z > 1e-6
    u = np.full(len(xyz), np.nan)
    v = np.full(len(xyz), np.nan)
    u[ok] = fx * p[ok, 0] / z[ok] + cx
    v[ok] = fy * p[ok, 1] / z[ok] + cy
    return u, v, z


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--camera-id", type=int, required=True)
    ap.add_argument("--gt", required=True, help="ground truth png for the mask")
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=960.0)
    ap.add_argument("--cy", type=float, default=540.0)
    ap.add_argument("--probe", action="store_true",
                    help="report which fraction of the points lands on the subject")
    args = ap.parse_args()

    cam = load_camera(args.cameras, args.camera_id)
    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)

    gt = np.asarray(Image.open(args.gt).convert("RGB"), np.float64)
    fg = gt.min(axis=2) < 250

    u, v, z = project(xyz, cam, args.fx, args.fy, args.cx, args.cy)
    inside = np.zeros(len(xyz), bool)
    ui = np.clip(np.round(u).astype(int), 0, gt.shape[1] - 1)
    vi = np.clip(np.round(v).astype(int), 0, gt.shape[0] - 1)
    valid = np.isfinite(u) & np.isfinite(v)
    inside[valid] = fg[vi[valid], ui[valid]]
    print("points=%d  projected-valid=%d  on-subject(GT fg)=%.2f%%" %
          (len(xyz), int(valid.sum()), 100.0 * inside.sum() / max(valid.sum(), 1)))

    # Colour consistency: the EDGS colours were sampled from the images, so
    # projecting them back and comparing with the ground truth pixel is a
    # sharp test of whether the assumed intrinsics are the ones the renderer
    # actually used.
    if all(k in d for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1) * SH_C0 + 0.5
        rgb = np.clip(rgb, 0.0, 1.0) * 255.0
        sel = valid & inside
        if sel.sum():
            px = gt[vi[sel], ui[sel]]
            mae = np.abs(px - rgb[sel]).mean(axis=0)
            # also compare against the GT *mean* colour of the subject, to
            # show that a wrong intrinsics only matches the average
            print("   投影点颜色 vs GT 像素: MAE R %.1f G %.1f B %.1f  (n=%d)" %
                  (mae[0], mae[1], mae[2], int(sel.sum())))
            print("   投影点平均颜色: R %.1f G %.1f B %.1f | GT 前景平均颜色: R %.1f G %.1f B %.1f" %
                  (rgb[sel].mean(axis=0)[0], rgb[sel].mean(axis=0)[1], rgb[sel].mean(axis=0)[2],
                   px.mean(axis=0)[0], px.mean(axis=0)[1], px.mean(axis=0)[2]))
            # standard deviation of the projected colours vs of the GT pixels:
            # a correct projection reproduces the texture, a wrong one
            # collapses it to the mean colour.
            print("   逐通道标准差  投影 R %.1f G %.1f B %.1f  |  GT R %.1f G %.1f B %.1f" %
                  (rgb[sel].std(axis=0)[0], rgb[sel].std(axis=0)[1], rgb[sel].std(axis=0)[2],
                   px.std(axis=0)[0], px.std(axis=0)[1], px.std(axis=0)[2]))
    return


if __name__ == "__main__":
    main()
