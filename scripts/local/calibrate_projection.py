#!/usr/bin/env python
"""Calibrate the projection convention against the data itself.

The EDGS seed colours *are* source-pixel colours, so the correct projection
must make the seed colour match the ground-truth pixel it lands on.  Trying the
handful of plausible conventions and keeping the one with the lowest MAE
removes any guesswork about the flip/transpose conventions.
"""
import itertools
import json
import os
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from scene.colmap_loader import qvec2rotmat, rotmat2qvec  # noqa: E402

SH_C0 = 0.28209479177387814


def load_ply(path):
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            chunk = fh.readline()
            header += chunk
        text = header.decode("ascii", errors="replace")
        n_vertex = 0
        props = []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("element vertex"):
                n_vertex = int(line.split()[-1])
            elif line.startswith("property") and n_vertex:
                parts = line.split()
                props.append((parts[-1], parts[1]))
        dtype = np.dtype([(name, "<f4") for name, _t in props])
        buf = np.frombuffer(fh.read(n_vertex * dtype.itemsize), dtype=dtype,
                            count=n_vertex)
    xyz = np.stack([buf["x"], buf["y"], buf["z"]], axis=1).astype(np.float64)
    dc = np.stack([buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"]],
                  axis=1).astype(np.float64)
    return xyz, dc * SH_C0 + 0.5


def variants(frame):
    """Return {name: (W2C, fl_x, fl_y, cx, cy)} candidates."""
    c2w = np.array(frame["transform_matrix"], dtype=np.float64)
    flip = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                     dtype=np.float64)
    out = {}
    for fname, M in (("flip", np.linalg.inv(c2w @ flip)),
                     ("noflip", np.linalg.inv(c2w))):
        R = np.transpose(qvec2rotmat(-rotmat2qvec(M[:3, :3])))
        T = M[:3, 3]
        # getWorld2View2(R, T) == inv([[R^T, T],[0,1]])
        W2C = np.linalg.inv(np.block([[R.T, T[:, None]], [np.zeros((1, 3)),
                                                             np.ones((1, 1))]]))
        out[fname] = (W2C, frame["fl_x"], frame["fl_y"], frame["cx"], frame["cy"])
    return out


def render_variant(xyz, W2C, flx, fly, cx, cy, w, h, y_sign):
    homo = np.concatenate([xyz, np.ones((len(xyz), 1))], axis=1)
    cam = homo @ W2C.T           # column-form W2C applied row-wise
    z = cam[:, 2]
    d = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = flx * cam[:, 0] / d + cx
    v = y_sign * fly * cam[:, 1] / d + cy
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z < 0)
    return u, v, inside


def main():
    tr = json.load(open(sys.argv[1]))
    img = np.array(Image.open(sys.argv[2]).convert("RGB")).astype(np.float64) / 255.0
    h, w = img.shape[:2]
    xyz, seed_rgb = load_ply(sys.argv[3])
    cam = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    frame = tr["frames"][cam]
    print("camera %d  fl=(%.1f, %.1f) c=(%.1f, %.1f) image=%dx%d" %
          (cam, frame["fl_x"], frame["fl_y"], frame["cx"], frame["cy"], w, h))
    best = None
    for (vname, (W2C, flx, fly, cx, cy)) in variants(frame).items():
        for y_sign in (1.0, -1.0):
            u, v, inside = render_variant(xyz, W2C, flx, fly, cx, cy, w, h, y_sign)
            if inside.sum() < 100:
                print("   %-8s y_sign=%+.0f  visible=%d (too few)" %
                      (vname, y_sign, inside.sum()))
                continue
            ui = np.clip(np.round(u[inside]).astype(int), 0, w - 1)
            vi = np.clip(np.round(v[inside]).astype(int), 0, h - 1)
            gt = img[vi, ui]
            mae = np.abs(seed_rgb[inside] - gt).mean()
            print("   %-8s y_sign=%+.0f  visible=%5d (%.1f%%)  MAE=%.4f" %
                  (vname, y_sign, inside.sum(), inside.mean() * 100, mae))
            if best is None or mae < best[0]:
                best = (mae, vname, y_sign)
    print("   BEST:", best)


if __name__ == "__main__":
    main()
