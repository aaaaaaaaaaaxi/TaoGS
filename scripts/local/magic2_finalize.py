#!/usr/bin/env python
"""Build the TaoGS source directory for 4K_Actor1_Magic_2.

Writes:
  source/transforms.json   NGP-style calibration for the 79 calibrated cameras
  source/points3d.ply      first-frame point cloud in the loader's xyz+rgb format

The first-frame point cloud ships as a 3D Gaussian Splatting PLY (SH
coefficients instead of plain RGB), so the DC term is converted back to RGB.
The loader's fetchPly() silently falls back to black colours when red/green/
blue are missing, which would poison the initial point colours.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parent))
import magic2_common as cfg

# 3DGS stores the DC spherical-harmonic term; colour = 0.5 + C0 * f_dc.
SH_C0 = 0.28209479177387814


def write_transforms(frames_count):
    sys.path.insert(0, str(cfg.REPO))
    from utils.sequence_utils import read_sequence_transforms

    colmap_source = cfg.WORK / "calib"
    (colmap_source / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    for name in ("cameras.bin", "images.bin"):
        target = colmap_source / "sparse" / "0" / name
        if not target.exists():
            target.write_bytes((cfg.SEQ / "colmap" / "sparse" / "0" / name).read_bytes())

    transforms = read_sequence_transforms(colmap_source)
    frames = transforms["frames"]
    cfg.SRC.mkdir(parents=True, exist_ok=True)
    (cfg.SRC / "transforms.json").write_text(
        json.dumps(dict(frames=frames), indent=2) + "\n")
    print(f"transforms.json: {len(frames)} cameras, "
          f"example size {frames[0]['w']}x{frames[0]['h']}", flush=True)
    return frames


def write_points():
    vertex = PlyData.read(str(cfg.FIRST_FRAME_PCD))["vertex"]
    fields = {e.name for e in vertex.properties}
    xyz = np.stack([np.asarray(vertex["x"]), np.asarray(vertex["y"]),
                    np.asarray(vertex["z"])], axis=1)
    if {"red", "green", "blue"} <= fields:
        rgb = np.stack([np.asarray(vertex["red"]), np.asarray(vertex["green"]),
                        np.asarray(vertex["blue"])], axis=1)
    else:
        dc = np.stack([np.asarray(vertex["f_dc_0"]), np.asarray(vertex["f_dc_1"]),
                       np.asarray(vertex["f_dc_2"])], axis=1)
        rgb = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)
        rgb = (rgb * 255.0).round().astype(np.uint8)
    cloud = np.zeros(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                      ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    cloud["x"], cloud["y"], cloud["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cloud["red"], cloud["green"], cloud["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    PlyData([PlyElement.describe(cloud, "vertex")]).write(str(cfg.SRC / "points3d.ply"))
    print(f"points3d.ply: {len(xyz)} points, rgb mean {rgb.reshape(-1, 3).mean(0).round(1)}",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=cfg.TOTAL_FRAMES)
    args = parser.parse_args()
    frames = write_transforms(args.frames)
    write_points()
    manifest = dict(
        source=str(cfg.SRC),
        dataset=str(cfg.SEQ),
        frames=args.frames,
        cameras=[int(Path(f["file_path"]).stem) for f in frames],
        camera_count=len(frames),
        image_size=[frames[0]["w"], frames[0]["h"]],
        calibration="COLMAP SIMPLE_RADIAL -> PINHOLE undistortion",
        alpha="RGBA matte preserved through undistortion",
        point_cloud=str(cfg.FIRST_FRAME_PCD),
    )
    (cfg.SRC / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("source tree ready", flush=True)


if __name__ == "__main__":
    main()
