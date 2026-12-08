#!/usr/bin/env python3
"""Frame-0 geometry statistics of a TaoGS run.

Reports the three quantities that decide whether the first frame is
reconstructable at all:

  * how much of the model is still inside the frustum of a narrow
    field-of-view camera (the model drifts out of it when the first frame has
    no anchor),
  * how large the Gaussians are (a disc that covers a large part of the frame
    destroys the detail it is supposed to carry),
  * how far the points travelled away from the EDGS initialisation.

Usage:
  python frame0_geometry_stats.py --run "LABEL=RUN_DIR" ... [--source-path DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402

SH_C0 = 0.28209479177387814


def load(run_dir, rel):
    path = os.path.join(run_dir, rel)
    if not os.path.exists(path):
        return None
    return read_ply(path)


def stats(run_dir, cams, camera_id):
    seed = load(run_dir, "motion/track/edgs_init/point_cloud_0.ply")
    motion = load(run_dir, "motion/track/ckt/point_cloud_0.ply")
    appear = load(run_dir, "appearance/ckt/point_cloud_0.ply")
    if seed is None or motion is None:
        return None

    def xyz_of(d):
        return np.stack([d["x"], d["y"], d["z"]], axis=1)

    seed_xyz = xyz_of(seed)
    motion_xyz = xyz_of(motion)

    cam = cams[camera_id]
    out = {"seed_n": len(seed_xyz), "motion_n": len(motion_xyz)}

    for tag, d, pts in (("seed", seed, seed_xyz), ("motion", motion, motion_xyz)):
        u, v, z = project(pts, cam)
        inb = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < cam["width"]) \
            & (v >= 0) & (v < cam["height"])
        out[tag + "_inframe"] = 100.0 * inb.mean()
        scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1)).max(axis=1)
        out[tag + "_scale_med"] = float(np.median(scl))
        out[tag + "_scale_max"] = float(scl.max())
        out[tag + "_scale_big"] = float(100.0 * (scl > 0.01).mean())
        rgb = np.clip(np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
                      * SH_C0 + 0.5, 0, 1)
        out[tag + "_gclamp"] = float(100.0 * (rgb[:, 1] <= 0).mean())
        out[tag + "_black"] = float(100.0 * (rgb.max(axis=1) <= 0).mean())

    # how far the points travelled from the initialisation
    from scipy.spatial import cKDTree
    tree = cKDTree(seed_xyz)
    dist, _ = tree.query(motion_xyz)
    out["drift_med"] = float(np.median(dist))
    tree2 = cKDTree(seed_xyz)
    spacing = float(np.mean(tree2.query(seed_xyz, k=2)[0][:, 1]))
    out["seed_spacing"] = spacing
    out["drift_ratio"] = out["drift_med"] / max(spacing, 1e-9)

    if appear is not None:
        d = appear
        pts = xyz_of(d)
        u, v, z = project(pts, cam)
        inb = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < cam["width"]) \
            & (v >= 0) & (v < cam["height"])
        out["appear_n"] = len(pts)
        out["appear_inframe"] = 100.0 * inb.mean()
        scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1)).max(axis=1)
        out["appear_scale_med"] = float(np.median(scl))
        out["appear_scale_max"] = float(scl.max())
        out["appear_scale_big"] = float(100.0 * (scl > 0.01).mean())
        rgb = np.clip(np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
                      * SH_C0 + 0.5, 0, 1)
        out["appear_gclamp"] = float(100.0 * (rgb[:, 1] <= 0).mean())
        out["appear_black"] = float(100.0 * (rgb.max(axis=1) <= 0).mean())
    return out


def all_camera_inframe(run_dir, cams):
    """Mean share of the model inside the frustum, averaged over all cameras."""
    out = {}
    for tag, rel in (("seed", "motion/track/edgs_init/point_cloud_0.ply"),
                     ("motion", "motion/track/ckt/point_cloud_0.ply"),
                     ("appear", "appearance/ckt/point_cloud_0.ply")):
        d = load(run_dir, rel)
        if d is None:
            continue
        pts = np.stack([d["x"], d["y"], d["z"]], axis=1)
        fr = []
        for cam in cams:
            u, v, z = project(pts, cam)
            inb = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < cam["width"]) \
                & (v >= 0) & (v < cam["height"])
            fr.append(100.0 * inb.mean())
        out[tag] = float(np.mean(fr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=RUN_DIR")
    ap.add_argument("--source-path", required=True,
                    help="prepared sequence whose transforms.json the renderer uses")
    ap.add_argument("--camera-id", type=int, default=3)
    ap.add_argument("--all-cameras", action="store_true",
                    help="also report the mean in-frame fraction over all cameras")
    args = ap.parse_args()

    cams = load_render_cameras(args.source_path, stage=2)
    print("camera %d: fx=%.1f fy=%.1f  (HFOV %.1f deg)" % (
        args.camera_id, cams[args.camera_id]["fx"], cams[args.camera_id]["fy"],
        np.degrees(2 * np.arctan(cams[args.camera_id]["width"] / (2 * cams[args.camera_id]["fx"])))))
    print()
    rows = []
    for spec in args.run:
        label, _, root = spec.partition("=")
        s = stats(root, cams, args.camera_id)
        if s is None:
            print("%-26s  (缺 checkpoint)" % label)
            continue
        rows.append((label, s))
    for label, s in rows:
        print("== %s" % label)
        print("   EDGS 种子      点数 %6d  在 cam%d 视野内 %6.2f%%  尺度中位 %.5f 最大 %.5f  >0.01 %5.1f%%  G钳位 %5.1f%%  纯黑 %5.1f%%" % (
            s["seed_n"], args.camera_id, s["seed_inframe"], s["seed_scale_med"],
            s["seed_scale_max"], s["seed_scale_big"], s["seed_gclamp"], s["seed_black"]))
        print("   运动帧0        点数 %6d  在 cam%d 视野内 %6.2f%%  尺度中位 %.5f 最大 %.5f  >0.01 %5.1f%%  G钳位 %5.1f%%  纯黑 %5.1f%%" % (
            s["motion_n"], args.camera_id, s["motion_inframe"], s["motion_scale_med"],
            s["motion_scale_max"], s["motion_scale_big"], s["motion_gclamp"], s["motion_black"]))
        if "appear_n" in s:
            print("   外观帧0        点数 %6d  在 cam%d 视野内 %6.2f%%  尺度中位 %.5f 最大 %.5f  >0.01 %5.1f%%  G钳位 %5.1f%%  纯黑 %5.1f%%" % (
                s["appear_n"], args.camera_id, s["appear_inframe"], s["appear_scale_med"],
                s["appear_scale_max"], s["appear_scale_big"], s["appear_gclamp"], s["appear_black"]))
        print("   漂移: 中位 %.4f (种子点间距 %.4f) = %.1f 倍点间距" % (
            s["drift_med"], s["seed_spacing"], s["drift_ratio"]))
        if args.all_cameras:
            s["all_cam_inframe"] = all_camera_inframe(root, cams)
            print("   32 机位平均在画面内: 种子 %.1f%%  运动帧0 %.1f%%  外观帧0 %s" % (
                s["all_cam_inframe"]["seed"], s["all_cam_inframe"]["motion"],
                ("%.1f%%" % s["all_cam_inframe"]["appear"])
                if "appear" in s["all_cam_inframe"] else "-"))
        print()


if __name__ == "__main__":
    main()
