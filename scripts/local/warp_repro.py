#!/usr/bin/env python3
"""Reproduce the TaoGS appearance warp on the CPU and measure its error.

The appearance stage never re-learns the geometry: every frame it takes the
frame-N appearance cloud and moves it with the motion field

    p' = sum_j w_j ( R_j p + t_j ),   w_j ~ 1/d_j,  j = 8 nearest motion points

where (R_j, t_j) is the rigid transform that carries motion point j from frame
N to frame N+1.  This script rebuilds that field from the motion checkpoints
and measures how far the predicted positions are from the positions the
appearance checkpoint actually has, as a function of the distance of the
appearance point to its nearest motion point.

If the error grows with that distance, the warp is extrapolating each local
rotation far away from its centre, and the error compounds over the frames.

    usage: warp_repro.py --run RUN --prepared P --frame 40
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def quat_to_rot(q):
    """q is (N,4) with w,x,y,z."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)


def quat_mul(a, b):
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=1)


def quat_conj(q):
    out = q.copy()
    out[:, 1:] *= -1
    return out


def load(path):
    d = read_ply(path)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    rot = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], axis=1)
    return xyz, rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run root")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    motion = os.path.join(args.run, "motion", "track")
    appear = os.path.join(args.run, "appearance")

    N = args.frame
    src_xyz, src_rot = load(os.path.join(motion, "ckt", "point_cloud_%d.ply" % N))
    dst_xyz, dst_rot = load(os.path.join(motion, "ckt", "point_cloud_%d.ply" % (N + 1)))
    aval = np.load(os.path.join(motion, "aval_indices", "aval_indices_%d.npy" % (N + 1)))
    K = min(len(aval), len(src_xyz), len(dst_xyz))
    print("frame %d -> %d : src %d, dst %d, aval %d (using %d)" %
          (N, N + 1, len(src_xyz), len(dst_xyz), len(aval), K))

    joint = src_xyz[:K]
    rel_q = quat_mul(dst_rot[:K], quat_conj(src_rot[:K]))
    rel_R = quat_to_rot(rel_q)
    rel_t = dst_xyz[:K] - np.einsum("nij,nj->ni", rel_R, joint)

    # the rotation magnitude of each motion point over this step
    ang = 2.0 * np.arccos(np.clip(np.abs(rel_q[:, 0]), 0, 1))
    print("per-point rotation over the step: median %.2f deg, 90%% %.2f deg, max %.2f deg" %
          (np.degrees(np.median(ang)), np.degrees(np.percentile(ang, 90)), np.degrees(ang.max())))
    step = np.linalg.norm(dst_xyz[:K] - src_xyz[:K], axis=1)
    print("per-point translation over the step: median %.4f, max %.4f" %
          (np.median(step), step.max()))

    cur_xyz, _ = load(os.path.join(appear, "ckt", "point_cloud_%d.ply" % N))
    nxt_xyz, _ = load(os.path.join(appear, "ckt", "point_cloud_%d.ply" % (N + 1)))
    k = min(len(cur_xyz), len(nxt_xyz))

    tree = cKDTree(joint)
    dist, idx = tree.query(cur_xyz[:k], k=args.k)
    w = 1.0 / (dist + 1e-6)
    w = w / w.sum(axis=1, keepdims=True)

    Rs = rel_R[idx]                      # (n,k,3,3)
    ts = rel_t[idx]                      # (n,k,3)
    p = cur_xyz[:k][:, None, :]
    warped = np.einsum("nkij,nkj->nki", Rs, p) + ts
    pred = (warped * w[:, :, None]).sum(axis=1)

    actual = nxt_xyz[:k]
    err = np.linalg.norm(pred - actual, axis=1)
    d1 = dist[:, 0]
    print()
    print("warp error vs the checkpoint: median %.4f, 90%% %.4f, max %.4f" %
          (np.median(err), np.percentile(err, 90), err.max()))

    print()
    print("%12s %10s %10s %10s" % ("d1 (to 1st NN)", "count", "med err", "med rot"))
    edges = [0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 1.0, 10.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (d1 >= lo) & (d1 < hi)
        if sel.sum() < 5:
            continue
        print("%12s %10d %10.4f %10.2f" %
              ("%.3f-%.3f" % (lo, hi), int(sel.sum()), np.median(err[sel]),
               np.degrees(np.median(ang[idx[sel, 0]]))))

    # how much of the error comes from the rotation term?
    only_t = (ts * w[:, :, None]).sum(axis=1)
    print()
    print("the translation part alone contributes a median of %.4f" %
          np.median(np.linalg.norm(only_t, axis=1)))


if __name__ == "__main__":
    main()
