#!/usr/bin/env python
"""Per-channel colour statistics for a 3DGS PLY.

Reports, for each of the three DC channels, the fraction of points whose
reconstructed RGB is clamped to 0 (``f_dc * SH_C0 + 0.5 <= 0``).  This is the
signature of a seed that was initialised from a *black* pixel, because
``RGB2SH(0.0) == -0.5 / SH_C0`` and the renderer clamps RGB at 0.
"""
import argparse
import os
import sys

import numpy as np

SH_C0 = 0.28209479177387814


def load_ply_dc(path):
    """Return (N,3) float32 array of f_dc_0..2 read from a binary PLY."""
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            chunk = fh.readline()
            if not chunk:
                raise ValueError("bad PLY header: %s" % path)
            header += chunk
        text = header.decode("ascii", errors="replace")
        fmt = "binary_little_endian" in text
        if not fmt:
            raise ValueError("only binary_little_endian supported: %s" % path)
        n_vertex = 0
        props = []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("element vertex"):
                n_vertex = int(line.split()[-1])
            elif line.startswith("property") and n_vertex:
                # only the vertex element's properties matter; the header
                # lists elements in order, and vertex comes first here.
                parts = line.split()
                props.append((parts[-1], parts[1]))
        idx = {name: i for i, (name, _t) in enumerate(props)}
        need = ["f_dc_0", "f_dc_1", "f_dc_2"]
        for name in need:
            if name not in idx:
                raise ValueError("%s lacks %s" % (path, name))
        dtype = np.dtype([(name, "<f4") for name, _t in props])
        buf = np.frombuffer(fh.read(n_vertex * dtype.itemsize), dtype=dtype,
                            count=n_vertex)
        dc = np.stack([buf[need[0]], buf[need[1]], buf[need[2]]], axis=1)
    return dc.astype(np.float64)


def report(path):
    dc = load_ply_dc(path)
    rgb = dc * SH_C0 + 0.5
    print("== %s" % path)
    print("   points=%d" % len(dc))
    for c, name in enumerate("RGB"):
        col = rgb[:, c]
        zero = float((col <= 0.0).mean())
        print("   %s: mean_rgb=%7.4f  min=%8.4f  max=%7.4f  P(clamped<=0)=%6.2f%%"
              % (name, col.mean(), col.min(), col.max(), zero * 100.0))
    allzero = (rgb <= 0.0).all(axis=1)
    anyzero = (rgb <= 0.0).any(axis=1)
    print("   all 3 channels clamped: %6.2f%%   any channel clamped: %6.2f%%"
          % (allzero.mean() * 100.0, anyzero.mean() * 100.0))
    # how many points are pure black in the source (rgb2sh input == 0)
    print("   f_dc range: [%.4f, %.4f] per-channel min"
          % (dc.min(), dc.min()))
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    for p in args.paths:
        if not os.path.exists(p):
            print("!! missing %s" % p)
            continue
        report(p)
    sys.exit(0)
