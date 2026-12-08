#!/usr/bin/env python3
"""Contact sheet of every camera's frame 0, to pick the frontal view.

The render pipeline needs to know which camera looks at the actor from the
front.  The source frames carry that information directly, so the sheet is
built from the undistorted RGBA frames of frame 0 and no training is needed.

Usage:
    python pick_front_cam.py --source <dir> [--frame 0] [--out <png>]
"""
import argparse
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True,
                    help="undistorted source tree (source/<frame>/<cam>.png)")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--thumb-w", type=int, default=260)
    args = ap.parse_args()

    frame_dir = args.source / str(args.frame)
    if not frame_dir.is_dir():
        raise SystemExit(f"no frame directory {frame_dir}")
    names = sorted((p for p in frame_dir.glob("*.png")),
                   key=lambda p: int(p.stem))
    if not names:
        raise SystemExit(f"no png files in {frame_dir}")

    first = Image.open(names[0])
    ratio = first.height / first.width
    thumb_h = int(round(args.thumb_w * ratio))
    label_h = 18
    title_h = 30
    pad = 4
    cols = args.cols
    rows = (len(names) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (args.thumb_w + pad) + pad,
                              title_h + rows * (thumb_h + label_h + pad) + pad),
                      (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), f"{args.source.name} frame {args.frame} - {len(names)} cameras",
              fill=(20, 20, 20))
    for index, path in enumerate(names):
        row, col = divmod(index, cols)
        x = pad + col * (args.thumb_w + pad)
        y = title_h + pad + row * (thumb_h + label_h + pad)
        image = Image.open(path).convert("RGB").resize(
            (args.thumb_w, thumb_h), Image.LANCZOS)
        sheet.paste(image, (x, y))
        draw.rectangle([x, y, x + args.thumb_w - 1, y + thumb_h - 1],
                       outline=(210, 210, 210))
        draw.text((x + 4, y + thumb_h + 3), f"cam {int(path.stem):02d}",
                  fill=(20, 20, 20))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"{len(names)} cameras -> {args.out}")
    print("camera ids: " + ", ".join(str(int(p.stem)) for p in names))


if __name__ == "__main__":
    main()
