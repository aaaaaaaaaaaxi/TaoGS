"""Compare a DualGS checkpoint with a TaoGS checkpoint on the same frames.

Same metrics as the frame-0 forensics: point count, scale distribution,
opacity, and how many Gaussians have their green channel clamped at zero by
the rasterizer (``0.5 + SH_C0 * f_dc <= 0``).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402

SH_C0 = 0.28209479177387814


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def stats(path, label):
    if not os.path.exists(path):
        print("   %-28s 缺失: %s" % (label, path))
        return None
    d = read_ply(path)
    n = len(d["x"])
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1) * SH_C0 + 0.5
    post = np.clip(rgb, 0.0, None)
    if "opacity" in d:
        opa = sigmoid(d["opacity"])
    else:
        opa = np.ones(n)
    if all(k in d for k in ("scale_0", "scale_1", "scale_2")):
        scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    elif "scale_0" in d:
        scl = np.exp(np.stack([d["scale_0"]] * 3, axis=1))
    else:
        scl = np.zeros((n, 3))
    mx = scl.max(axis=1)

    print("   %-28s 点数 %7d | 尺度中位 %.5f 最大 %.5f >0.01 %5.1f%% | 不透明中位 %.3f >0.9 %5.1f%% | "
          "G钳位 %5.1f%% 纯黑 %5.1f%% | 半径中位 %.4f" % (
              label, n, np.median(mx), mx.max(), 100 * float((mx > 0.01).mean()),
              np.median(opa), 100 * float((opa > 0.9).mean()),
              100 * float((post[:, 1] <= 0).mean()),
              100 * float((post.max(axis=1) <= 0).mean()),
              float(np.median(np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)))))
    return {"n": n, "scale_med": float(np.median(mx)), "scale_max": float(mx.max()),
            "big": 100 * float((mx > 0.01).mean()),
            "opa_med": float(np.median(opa)), "opa_hi": 100 * float((opa > 0.9).mean()),
            "gclamp": 100 * float((post[:, 1] <= 0).mean()),
            "black": 100 * float((post.max(axis=1) <= 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", action="append", required=True,
                    metavar="LABEL=PATH")
    args = ap.parse_args()
    for spec in args.pairs:
        label, path = spec.split("=", 1)
        print("== %s" % label)
        stats(path, os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path))


if __name__ == "__main__":
    main()
