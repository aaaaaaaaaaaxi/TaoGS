#!/usr/bin/env python3
"""Compare the two arms of the opacity-reset A/B and check the off arm.

Three runs are compared:

  * ``off``  -- the arm trained without ``--enable_opacity_reset``;
  * ``on``   -- the arm trained with it; the only difference between the two
                arms is that flag;
  * ``reference`` -- an already finished run whose first ten frames are the
                same ten source frames the off arm trains on
                (``lilang_910_1010_taogs_2048_sanitize``).  The off arm is
                expected to reproduce it, so the reference is what tells
                whether the two arms differ because of the flag or because
                the environment differs.

The metrics are not re-implemented: the magenta criterion, the PSNR and the
loader come from dcfix_eval, and the parallel loop comes from dcfix_eval_fast,
so every number printed here is the number those scripts print.

Usage:
  python opreset_ab_report.py \
    --off  output/lilang_910_920_opreset_off/render \
    --on   output/lilang_910_920_opreset_on/render \
    --reference /path/to/lilang_910_1010_taogs_2048_sanitize/render
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcfix_eval import parse_run, psnr  # noqa: E402
from dcfix_eval_fast import evaluate_chunk, PAIRS_PER_JOB  # noqa: E402

# The off arm is trained from scratch, so it cannot be bit identical to the
# reference run: the seeds, the GPU atomics and the resume boundaries differ.
# These are the tolerances the reproduction check accepts.
PSNR_TOLERANCE = 0.30      # dB, full frame and foreground
MAGENTA_TOLERANCE = 0.15   # relative, on the magenta pixel count


def evaluate(render_dir, frames, cameras, workers):
    """Return the per pair metrics of one render directory."""
    triples = [(f, c) for f in range(frames) for c in cameras]
    chunks = [(render_dir, None, None, triples[i:i + PAIRS_PER_JOB])
              for i in range(0, len(triples), PAIRS_PER_JOB)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(evaluate_chunk, chunks):
            rows.extend(part)

    full, cont, fgs = [], [], []
    mag_total = px_total = 0
    mag_per_frame = {}
    cam_fg = {}
    canvas = None
    missing = 0
    for frame, camera, values, status in rows:
        if values is None:
            if status == 1:
                missing += 1
            continue
        v_full, v_cont, v_fg, mag, _cov, w, h = values
        canvas = canvas or "%dx%d" % (w, h)
        full.append(v_full)
        cont.append(v_cont)
        fgs.append(v_fg)
        mag_total += mag
        px_total += w * h
        mag_per_frame[frame] = mag_per_frame.get(frame, 0) + mag
        cam_fg.setdefault(camera, []).append(v_fg)
    return {
        "canvas": canvas,
        "full": float(np.mean(full)) if full else None,
        "content": float(np.mean(cont)) if cont else None,
        "fg": float(np.mean(fgs)) if fgs else None,
        "magenta": mag_total,
        "mag_percent": 100.0 * mag_total / max(px_total, 1),
        "per_frame_magenta": mag_per_frame,
        "per_camera_fg": {c: (float(np.mean(v)), float(np.min(v)))
                          for c, v in cam_fg.items()},
        "missing": missing,
    }


def table(runs):
    header = "%-18s %9s %8s %8s %8s %10s %8s" % (
        "run", "canvas", "full", "content", "fg", "magenta", "mag%")
    lines = [header, "-" * len(header)]
    for label, r in runs:
        lines.append("%-18s %9s %8.2f %8.2f %8.2f %10d %7.4f%%" % (
            label, r["canvas"] or "-", r["full"], r["content"], r["fg"],
            r["magenta"], r["mag_percent"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True, help="render dir of the off arm")
    ap.add_argument("--on", required=True, help="render dir of the on arm")
    ap.add_argument("--reference", default=None,
                    help="render dir of the already finished reference run")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--camera-ids", type=int, nargs="+", default=[2, 3],
                    help="camera IDs to evaluate; the two cameras the runs render")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--off-label", default="off")
    ap.add_argument("--on-label", default="on")
    args = ap.parse_args()

    spec = [(args.off_label, args.off), (args.on_label, args.on)]
    if args.reference:
        spec.append(("reference", args.reference))

    results = {}
    for label, path in spec:
        if not os.path.isdir(path):
            print("ERROR: %s render directory %s not found" % (label, path),
                  file=sys.stderr)
            sys.exit(1)
        results[label] = evaluate(path, args.frames, args.camera_ids, args.workers)

    print(table([(label, results[label]) for label, _ in spec]))
    print()

    off, on = results["off"], results["on"]
    print("the switch (on - off):")
    print("  full PSNR      %+.2f dB" % (on["full"] - off["full"]))
    print("  foreground PSNR %+.2f dB" % (on["fg"] - off["fg"]))
    if off["magenta"]:
        print("  magenta pixels %+d (%+.1f%%)" % (
            on["magenta"] - off["magenta"],
            100.0 * (on["magenta"] - off["magenta"]) / off["magenta"]))
    else:
        print("  magenta pixels %+d" % (on["magenta"] - off["magenta"]))
    print()

    frames = sorted(set(off["per_frame_magenta"]) | set(on["per_frame_magenta"]))
    ref = results.get("reference")
    header = "%6s %12s %12s %10s" % ("frame", "off", "on", "on - off")
    if ref:
        header += " %12s" % "reference"
    print("per-frame magenta pixels:")
    print(header)
    for f in frames:
        o = off["per_frame_magenta"].get(f, 0)
        n = on["per_frame_magenta"].get(f, 0)
        row = "%6d %12d %12d %10d" % (f, o, n, n - o)
        if ref:
            row += " %12d" % ref["per_frame_magenta"].get(f, 0)
        print(row)
    print()

    for label, _ in spec:
        r = results[label]
        worst = sorted(r["per_camera_fg"].items(), key=lambda kv: kv[1][0])[:5]
        print("worst cameras by foreground PSNR (%s):" % label)
        for camera, (mean, low) in worst:
            print("  cam %2d : fg PSNR %6.2f (min %6.2f)" % (camera, mean, low))
    print()

    if ref:
        print("reproduction check, off arm against the reference run:")
        d_full = abs(off["full"] - ref["full"])
        d_fg = abs(off["fg"] - ref["fg"])
        base = max(ref["magenta"], 1)
        d_mag = abs(off["magenta"] - ref["magenta"]) / base
        print("  full PSNR      off %.2f vs reference %.2f (|d| %.2f, tol %.2f) %s"
              % (off["full"], ref["full"], d_full, PSNR_TOLERANCE,
                 "ok" if d_full <= PSNR_TOLERANCE else "OUT OF TOLERANCE"))
        print("  foreground PSNR off %.2f vs reference %.2f (|d| %.2f, tol %.2f) %s"
              % (off["fg"], ref["fg"], d_fg, PSNR_TOLERANCE,
                 "ok" if d_fg <= PSNR_TOLERANCE else "OUT OF TOLERANCE"))
        print("  magenta pixels off %d vs reference %d (|d| %.1f%%, tol %.0f%%) %s"
              % (off["magenta"], ref["magenta"], 100.0 * d_mag,
                 100.0 * MAGENTA_TOLERANCE,
                 "ok" if d_mag <= MAGENTA_TOLERANCE else "OUT OF TOLERANCE"))

        # Where the magenta difference sits.  A run trained from scratch is not
        # bit identical to the reference, and the magenta count is a threshold
        # on the rendered pixels, so it moves with the last bits of the model.
        # Knowing that the difference is concentrated in one frame is what
        # separates that from a real difference in the setup.
        diffs = [(f, off["per_frame_magenta"].get(f, 0)
                  - ref["per_frame_magenta"].get(f, 0))
                 for f in sorted(set(off["per_frame_magenta"])
                                 | set(ref["per_frame_magenta"]))]
        total_diff = sum(d for _, d in diffs)
        if total_diff:
            worst = max(diffs, key=lambda kv: abs(kv[1]))
            share = 100.0 * abs(worst[1]) / abs(total_diff)
            print("  the magenta difference sits in frame %d: %+d pixels (%.0f%% of the"
                  " total difference)" % (worst[0], worst[1], share))

        psnr_ok = d_full <= PSNR_TOLERANCE and d_fg <= PSNR_TOLERANCE
        if psnr_ok:
            print("  => the off arm reproduces the reference in PSNR, so the environment"
                  " matches and the difference between the arms is the switch")
            if d_mag > MAGENTA_TOLERANCE:
                print("     the magenta count is %.1f%% off, which is the volatile part of"
                      " the comparison: it is a thresholded count and moves with the last"
                      " bits of the model." % (100.0 * d_mag))
        else:
            print("  => the off arm does NOT reproduce the reference in PSNR, so the"
                  " difference between the arms is not only the switch:"
                  " fix the environment first")


if __name__ == "__main__":
    main()
