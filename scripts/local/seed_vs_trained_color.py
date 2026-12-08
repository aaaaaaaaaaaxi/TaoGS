#!/usr/bin/env python
"""Per-point comparison: what the seed pixel said vs. what the model learned.

For the motion stage, frame 0 is initialised from the EDGS correspondences and
the seeds are coloured with the *actual pixel colour* of the image at that
keypoint (``RGB2SH(kptsA_color / 255)``).  The motion checkpoint therefore
contains the same points in the same order, so we can compare, point by point:

    seed_rgb   = f_dc_seed * SH_C0 + 0.5     (== the source pixel colour)
    trained_rgb= f_dc_ckt  * SH_C0 + 0.5     (== what the model converged to)

Grouping the points by how green the source pixel was answers the question
"did the model crush green on pixels that are actually green/white?", which
is what makes a white sleeve render magenta.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ply_channel_stats import load_ply_dc  # noqa: E402

SH_C0 = 0.28209479177387814


def load_xyz(path):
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
    return np.stack([buf["x"], buf["y"], buf["z"]], axis=1).astype(np.float64)


def bucket_report(seed_rgb, trained_rgb, tag):
    """Bucket points by the seed green level and report the learned green."""
    print("== %s" % tag)
    g_seed = seed_rgb[:, 1]
    g_trained = trained_rgb[:, 1]
    edges = [0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 1.01]
    labels = ["0.00-0.05", "0.05-0.15", "0.15-0.30", "0.30-0.50",
              "0.50-0.70", "0.70-1.00"]
    print("   %-12s %8s %10s %10s %10s %10s" %
          ("seed G", "n", "mean G seed", "mean G trained", "dG", "%G<=0"))
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        m = (g_seed >= lo) & (g_seed < hi)
        if not m.any():
            continue
        d = g_trained[m].mean() - g_seed[m].mean()
        print("   %-12s %8d %10.4f %10.4f %+10.4f %9.1f%%" %
              (lab, int(m.sum()), g_seed[m].mean(), g_trained[m].mean(), d,
               (g_trained[m] <= 0).mean() * 100.0))

    # the decisive subset: pixels that were clearly green-ish / white
    white = g_seed > 0.5
    if white.any():
        print("   -> white-ish pixels (seed G>0.5): n=%d  seed G=%.4f  "
              "trained G=%.4f  dG=%+.4f  trained G<=0 in %.1f%%" %
              (int(white.sum()), g_seed[white].mean(), g_trained[white].mean(),
               g_trained[white].mean() - g_seed[white].mean(),
               (g_trained[white] <= 0).mean() * 100.0))
        # what does the trained colour of those points look like in RGB?
        tr = trained_rgb[white]
        print("   -> their learned RGB mean = (%.4f, %.4f, %.4f)  "
              "seed RGB mean = (%.4f, %.4f, %.4f)" %
              (tr[:, 0].mean(), tr[:, 1].mean(), tr[:, 2].mean(),
               seed_rgb[white, 0].mean(), g_seed[white].mean(),
               seed_rgb[white, 2].mean()))
    red = g_seed < 0.05
    if red.any():
        print("   -> red-ish pixels (seed G<0.05): n=%d  seed G=%.4f  "
              "trained G=%.4f" %
              (int(red.sum()), g_seed[red].mean(), g_trained[red].mean()))
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True, help="edgs_init/point_cloud_0.ply")
    ap.add_argument("--trained", required=True, help="motion ckt/point_cloud_0.ply")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    seed_xyz = load_xyz(args.seed)
    trained_xyz = load_xyz(args.trained)
    if seed_xyz.shape != trained_xyz.shape:
        print("!! point count mismatch: seed=%s trained=%s" %
              (seed_xyz.shape, trained_xyz.shape))
    same = np.allclose(seed_xyz, trained_xyz, atol=1e-5)
    print("seed points=%d  trained points=%d  same geometry=%s" %
          (len(seed_xyz), len(trained_xyz), same))
    if not same:
        d = np.linalg.norm(seed_xyz[:min(len(seed_xyz), len(trained_xyz))] -
                           trained_xyz[:min(len(seed_xyz), len(trained_xyz))],
                           axis=1)
        print("   xyz median delta = %.6f  max = %.6f" %
              (np.median(d), d.max()))

    seed_rgb = load_ply_dc(args.seed) * SH_C0 + 0.5
    trained_rgb = load_ply_dc(args.trained) * SH_C0 + 0.5
    bucket_report(seed_rgb, trained_rgb,
                  args.tag or ("%s -> %s" % (args.seed, args.trained)))

    # global per-channel drift
    print("   per-channel mean: seed=(%.4f, %.4f, %.4f)  trained=(%.4f, %.4f, %.4f)"
          % (seed_rgb[:, 0].mean(), seed_rgb[:, 1].mean(), seed_rgb[:, 2].mean(),
             trained_rgb[:, 0].mean(), trained_rgb[:, 1].mean(),
             trained_rgb[:, 2].mean()))
    for c, nm in enumerate("RGB"):
        cl_seed = (seed_rgb[:, c] <= 0).mean() * 100.0
        cl_tr = (trained_rgb[:, c] <= 0).mean() * 100.0
        print("   %s clamped<=0: seed %6.2f%%  ->  trained %6.2f%%" %
              (nm, cl_seed, cl_tr))


if __name__ == "__main__":
    main()
