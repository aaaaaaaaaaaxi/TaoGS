#!/usr/bin/env python3
"""Compute the exact camera that render.py uses, and project Gaussians with it.

render.py does *not* use the ``cameras.json`` that training writes; it calls
``scene.dataset_readers.readCamerasFromTransforms(source_path, "transforms.json",
..., stage=2)`` and then ``cameraList_from_camInfos``.  This module reproduces
that camera in numpy (no CUDA required) so that a checkpoint can be projected
and compared with the rendered images on a login node.
"""
import json
import os

import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from scene.colmap_loader import qvec2rotmat, rotmat2qvec
except ImportError:
    # plyfile is not installed on every login node; the helpers are local.
    from quat import qvec2rotmat, rotmat2qvec

_FLIP = np.array([
    [1, 0, 0, 0],
    [0, -1, 0, 0],
    [0, 0, -1, 0],
    [0, 0, 0, 1],
])


def load_render_cameras(source_path, stage=2):
    """Return a list of dicts with the same geometry the renderer uses."""
    with open(os.path.join(source_path, "transforms.json")) as fh:
        contents = json.load(fh)
    frames = sorted(contents["frames"],
                    key=lambda f: int(os.path.basename(f["file_path"]).split(".")[0]))
    cams = []
    for idx, frame in enumerate(frames):
        matrix = np.linalg.inv(np.matmul(np.array(frame["transform_matrix"]), _FLIP))
        R = np.transpose(qvec2rotmat(-rotmat2qvec(matrix[:3, :3])))
        T = matrix[:3, 3]
        fx, fy = float(frame["fl_x"]), float(frame["fl_y"])
        w, h = int(frame["w"]), int(frame["h"])
        if stage == 1:
            target_w = min([3840, 1920, 960], key=lambda t: abs(t - w))
            target_h = {3840: 2160, 1920: 1080, 960: 540}[target_w]
            fx *= target_w / w
            fy *= target_h / h
            w, h = target_w, target_h
        cams.append({
            "id": idx, "R": R, "T": T, "fx": fx, "fy": fy,
            "width": w, "height": h,
            "cx": w / 2.0, "cy": h / 2.0,
            "image_name": os.path.basename(frame["file_path"]),
        })
    return cams


def project(xyz, cam):
    """Project world points the way the renderer does: p_view = R p + T."""
    p = xyz @ cam["R"].T + cam["T"]
    z = p[:, 2]
    ok = z > 1e-6
    u = np.full(len(xyz), np.nan)
    v = np.full(len(xyz), np.nan)
    u[ok] = cam["fx"] * p[ok, 0] / z[ok] + cam["cx"]
    v[ok] = cam["fy"] * p[ok, 1] / z[ok] + cam["cy"]
    return u, v, z
