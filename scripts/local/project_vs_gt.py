#!/usr/bin/env python
"""Project a Gaussian point cloud into a camera and compare its colour with
the ground-truth pixel it lands on.

This answers the question the seed/trained comparison cannot: *is the model
crushing green on pixels that are actually green or white?*  It needs no
correspondence between two point clouds, so it works for the motion checkpoint
and for the densified appearance checkpoint alike.

The camera model is copied from scene/dataset_readers.py + utils/graphics_utils.py
so that the projection is bit-for-bit the one the rasteriser uses.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from scene.colmap_loader import qvec2rotmat, rotmat2qvec  # noqa: E402
from utils.graphics_utils import getWorld2View2, getProjectionMatrix  # noqa: E402

SH_C0 = 0.28209479177387814


# ----------------------------------------------------------------- PLY reader
def load_ply(path):
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            chunk = fh.readline()
            if not chunk:
                raise ValueError("bad PLY header: %s" % path)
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
    return xyz, dc


# ---------------------------------------------------------------- camera model
def build_camera(frame, width, height):
    flip_mat = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                        dtype=np.float64)
    matrix = np.linalg.inv(np.matmul(np.array(frame["transform_matrix"]), flip_mat))
    R = np.transpose(qvec2rotmat(-rotmat2qvec(matrix[:3, :3])))
    T = matrix[:3, 3]
    # getWorld2View2 returns the row-major world-to-camera matrix M; the
    # rasteriser consumes its transpose (see scene/cameras.py), which is
    # equivalent to transforming row vectors as p_row @ M.
    W2C = getWorld2View2(R, T).astype(np.float64)
    cam_center = np.linalg.inv(W2C)[:3, 3]
    P = getProjectionMatrix(znear=0.01, zfar=100.0,
                            fovX=2 * np.arctan(width / (2 * frame["fl_x"])),
                            fovY=2 * np.arctan(height / (2 * frame["fl_y"])))
    P = P.numpy().astype(np.float64)
    return W2C, P, cam_center


def project(xyz, W2C, P, width, height):
    """Return (u, v, depth) in pixel coordinates, plus a validity mask."""
    homo = np.concatenate([xyz, np.ones((len(xyz), 1))], axis=1)
    view = homo @ W2C
    proj = view @ P
    w = proj[:, 3:4]
    valid = np.abs(w[:, 0]) > 1e-9
    ndc = proj[:, :3] / np.where(valid[:, None], w, 1.0)
    u = ((ndc[:, 0] + 1.0) * width - 1.0) * 0.5
    v = ((ndc[:, 1] + 1.0) * height - 1.0) * 0.5
    depth = -view[:, 2]          # 3DGS cameras look down -Z
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (depth > 1e-6) & valid
    return u, v, depth, inside


def sample(img, u, v):
    h, w = img.shape[:2]
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    vi = np.clip(np.round(v).astype(int), 0, h - 1)
    return img[vi, ui]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--image", required=True, help="gt png for that camera/frame")
    ap.add_argument("--ply", required=True)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import json
    with open(args.transforms) as fh:
        tr = json.load(fh)
    frame = tr["frames"][args.camera]
    img = np.array(Image.open(args.image).convert("RGB")).astype(np.float64) / 255.0
    h, w = img.shape[:2]

    W2C, P, center = build_camera(frame, w, h)
    xyz, dc = load_ply(args.ply)
    rgb = dc * SH_C0 + 0.5
    u, v, depth, inside = project(xyz, W2C, P, w, h)
    gt = sample(img, u, v)

    print("== %s" % (args.tag or args.ply))
    print("   image %dx%d  camera %d  points=%d  visible=%d (%.1f%%)" %
          (w, h, args.camera, len(xyz), int(inside.sum()), inside.mean() * 100))
    print("   camera centre = %s" % np.round(center, 4))

    g_gt = gt[inside, 1]
    g_cl = rgb[inside, 1]
    print("   green:  gt mean=%.4f   model mean=%.4f" % (g_gt.mean(), g_cl.mean()))
    print("   per-channel model-vs-gt MAE: %s" %
          np.round(np.abs(rgb[inside] - gt[inside]).mean(axis=0), 4))

    # self-check: for the EDGS seed the colour IS the source pixel colour
    edges = [0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 1.01]
    labels = ["0.00-0.05", "0.05-0.15", "0.15-0.30", "0.30-0.50",
              "0.50-0.70", "0.70-1.00"]
    print("   %-12s %8s %10s %10s %10s %10s" %
          ("gt G", "n", "gt G", "model G", "dG", "%model<=0"))
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        m = inside & (g_gt >= lo) & (g_gt < hi)
        if not m.any():
            continue
        print("   %-12s %8d %10.4f %10.4f %+10.4f %9.1f%%" %
              (lab, int(m.sum()), g_gt[m].mean(), g_cl[m].mean(),
               g_cl[m].mean() - g_gt[m].mean(), (g_cl[m] <= 0).mean() * 100))

    white = inside & (g_gt > 0.5)
    if white.any():
        print("   -> gt-bright pixels (gt G>0.5): n=%d  gt RGB=(%.4f,%.4f,%.4f)"
              "  model RGB=(%.4f,%.4f,%.4f)" %
              (int(white.sum()), gt[white, 0].mean(), gt[white, 1].mean(),
               gt[white, 2].mean(), rgb[white, 0].mean(), rgb[white, 1].mean(),
               rgb[white, 2].mean()))
    print()


if __name__ == "__main__":
    main()
