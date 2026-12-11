#!/usr/bin/env python
"""Work out the point budget of a run, the way train.py works it out.

The budget buys pixels, not points, so the number of points a run needs
depends on how much subject its canvas shows.  train.py works that out when
the budget switches are left at their automatic default, but the number then
only appears inside the training output.  This script answers the same
question on its own, so that a pipeline can print the number it is going to
train with and record it next to the run.

Usage:
  python resolve_point_budget.py PREPARED_DIR [--base N] [--explain]

  PREPARED_DIR   the prepared sequence (the one that holds image_white)
  --base N       the budget of the reference 1920x1080 canvas (default 20000)
  --explain      print how the number was reached, on stderr

The number is printed on stdout and nothing else, so the output can be used
as a command substitution.  The geometry comes from the same file train.py
reads it from -- image_white/transforms.json -- and the arithmetic is the
same function, so the two cannot drift apart.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.point_budget import (  # noqa: E402
    BASE_TARGET_POINTS,
    read_canvas_geometry,
    resolve_point_budget,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", help="the prepared sequence directory")
    parser.add_argument("--base", type=int, default=BASE_TARGET_POINTS,
                        help="budget of the reference 1920x1080 canvas (default %d)"
                             % BASE_TARGET_POINTS)
    parser.add_argument("--explain", action="store_true",
                        help="print how the number was reached, on stderr")
    args = parser.parse_args()

    if args.base < 1:
        parser.error("--base must be a positive point count")

    image_white = os.path.join(args.prepared, "image_white")
    if not os.path.isdir(image_white):
        print("ERROR: %s does not hold a prepared sequence" % args.prepared,
              file=sys.stderr)
        return 1

    geometry = read_canvas_geometry(image_white)
    if geometry is None:
        # A dataset prepared before the key existed, or a plain COLMAP
        # scene: the base budget is used, the way train.py uses it.
        if args.explain:
            print("[point budget] %s carries no canvas geometry, so the base "
                  "budget of %d points is used" % (image_white, args.base),
                  file=sys.stderr)
        print(args.base)
        return 0

    if args.explain:
        print("[point budget] content %s of canvas %s, reference content %s: "
              "base %d points"
              % (geometry.get("content_size"), geometry.get("canvas_size"),
                 geometry.get("reference_content_size"), args.base),
              file=sys.stderr)
    print(resolve_point_budget(args.base, geometry))
    return 0


if __name__ == "__main__":
    sys.exit(main())
