#!/usr/bin/env python
"""Undistort the matted frames while keeping the alpha channel.

COLMAP's own image undistorter can only write RGB, and pycolmap's Bitmap is
limited to 1 or 3 channels as well, so the remap is computed explicitly from
the COLMAP camera models and applied with cv2.remap to all four channels.

For an output pixel of the undistorted camera the source position is

    u = (col + 0.5 - cx_u) / f_u
    v = (row + 0.5 - cy_u) / f_u
    k = 1 + k1 * (u*u + v*v)          # SIMPLE_RADIAL
    x = u * k * f_d + cx_d - 0.5
    y = v * k * f_d + cy_d - 0.5

which reproduces COLMAP's own output to within one intensity level.
"""
import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import magic2_common as cfg

PNG_ARGS = [cv2.IMWRITE_PNG_COMPRESSION, 1]

_DISTORTED = None
_UNDISTORTED = None
_NAMES = None


def load_models():
    global _DISTORTED, _UNDISTORTED
    colmap = cfg.colmap_module()
    _DISTORTED = colmap.read_intrinsics_binary(str(cfg.SEQ / "sparse" / "0" / "cameras.bin"))
    _UNDISTORTED = colmap.read_intrinsics_binary(
        str(cfg.SEQ / "colmap" / "sparse" / "0" / "cameras.bin"))


def build_map(dcam, ucam):
    d_f, d_cx, d_cy, d_k1 = dcam.params
    u_fx, u_fy, u_cx, u_cy = ucam.params
    cols = np.arange(ucam.width, dtype=np.float64)[None, :]
    rows = np.arange(ucam.height, dtype=np.float64)[:, None]
    u = (cols + 0.5 - u_cx) / u_fx
    v = (rows + 0.5 - u_cy) / u_fy
    radial = 1.0 + d_k1 * (u * u + v * v)
    map_x = (u * radial * d_f + d_cx - 0.5).astype(np.float32)
    map_y = (v * radial * d_f + d_cy - 0.5).astype(np.float32)
    return map_x, map_y


def undistort_one(job):
    frame, name, camera_id = job
    target = cfg.SRC / str(frame) / name
    if cfg.png_is_complete(target):
        return name, "skipped"
    source = cfg.COM / str(frame) / name
    rgba = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if rgba is None:
        return name, f"missing {source}"
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        return name, f"unexpected shape {rgba.shape}"
    dcam = _DISTORTED[camera_id]
    ucam = _UNDISTORTED[camera_id]
    map_x, map_y = build_map(dcam, ucam)
    warped = cv2.remap(rgba, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255, 255))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.png")
    if not cv2.imwrite(str(temporary), warped, PNG_ARGS):
        return name, f"write failed {temporary}"
    os.replace(temporary, target)
    return name, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=cfg.TOTAL_FRAMES)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cameras", type=int, default=0,
                        help="limit the number of cameras (0 = all); used for smoke tests")
    args = parser.parse_args()

    load_models()
    mapping = cfg.calibrated_cameras()
    names = cfg.camera_names()
    if args.cameras:
        names = names[:args.cameras]
    print(f"undistorting {len(names)} cameras x {args.frames} frames -> {cfg.SRC}", flush=True)

    for frame in range(args.frames):
        jobs = [(frame, name, mapping[name]) for name in names]
        results = []
        if args.workers > 1:
            with mp.Pool(args.workers) as pool:
                results = pool.map(undistort_one, jobs, chunksize=1)
        else:
            results = [undistort_one(job) for job in jobs]
        failed = [(name, status) for name, status in results if status not in ("ok", "skipped")]
        if failed:
            raise SystemExit(f"frame {frame} failed: {failed}")
        if frame % 10 == 0 or frame == args.frames - 1:
            print(f"  frame {frame + 1}/{args.frames}", flush=True)
    print("undistortion done", flush=True)


if __name__ == "__main__":
    main()
