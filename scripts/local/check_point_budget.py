#!/usr/bin/env python3
"""Check the point budget that the training stage derives from a canvas.

The motion stage is budgeted in Gaussians, but the budget has to buy pixels.
This script prints the content box of a prepared dataset, the reference box it
is scaled against, and the resulting point count and point density, so the
numbers can be checked without running the training.

    python scripts/local/check_point_budget.py
    python scripts/local/check_point_budget.py --prepared <prepared>/image_white
    python scripts/local/check_point_budget.py --prepared <dir> --expected 38569

With --expected the script exits non-zero when the prepared dataset does not
resolve to that many points.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.point_budget import (
    AUTO_TARGET_POINTS,
    BASE_TARGET_POINTS,
    REFERENCE_CANVAS,
    content_box,
    read_canvas_geometry,
    scaled_target_points,
)

# The lilang source is 4096x3000, so these are the numbers every canvas of
# that sequence produces.
SOURCE_SIZE = (4096, 3000)
CANVASES = [(1920, 1080), (2048, 1500), (2560, 1440), (3840, 2160), (960, 540)]


def print_table():
    reference = content_box(SOURCE_SIZE, REFERENCE_CANVAS, True)
    print("reference canvas %dx%d -> content %dx%d, base budget %d points"
          % (REFERENCE_CANVAS[0], REFERENCE_CANVAS[1], reference[0], reference[1],
             BASE_TARGET_POINTS))
    print("%-14s %-14s %-10s %-12s" % ("canvas", "content", "points", "points/kpx"))
    for canvas in CANVASES:
        box = content_box(SOURCE_SIZE, canvas, True)
        points = scaled_target_points(BASE_TARGET_POINTS, box, reference)
        print("%-14s %-14s %-10d %-12.1f"
              % ("%dx%d" % canvas, "%dx%d" % box, points,
                 points / (box[0] * box[1]) * 1000))


def check_prepared(path, expected):
    geometry = read_canvas_geometry(path)
    if geometry is None:
        print("FAIL: %s carries no canvas geometry" % path)
        return 1
    content = geometry["content_size"]
    reference = geometry["reference_content_size"]
    points = scaled_target_points(BASE_TARGET_POINTS, content, reference)
    print("prepared %s" % path)
    print("  canvas            %s" % geometry.get("canvas_size"))
    print("  content box       %s (offset %s)"
          % (content, geometry.get("content_offset")))
    print("  reference box     %s of canvas %s"
          % (reference, geometry.get("reference_canvas_size")))
    print("  auto budget       %d points (%.1f per kpx)"
          % (points, points / (content[0] * content[1]) * 1000))
    if expected is not None and points != expected:
        print("FAIL: expected %d points, got %d" % (expected, points))
        return 1
    print("OK")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path,
                        help="prepared dataset directory (the one holding transforms.json)")
    parser.add_argument("--expected", type=int,
                        help="fail unless the prepared dataset resolves to this many points")
    args = parser.parse_args()
    print_table()
    if args.prepared is None:
        return 0
    print()
    return check_prepared(args.prepared, args.expected)


if __name__ == "__main__":
    sys.exit(main())
