#!/usr/bin/env python3
"""Build a labelled grid contact sheet from a rendered TaoGS frame.

The per-camera renders of one frame are scattered over many files
(``<frame>_<camera>.png``).  A grid sheet puts them side by side in camera
order so a whole capture rig can be judged at a glance, which a stacked
GT-vs-render sheet from make_preview.py cannot do for 32 views.

Usage:
    python make_camera_grid.py --render-dir <dir> --out <png>
                               [--gt-dir <dir>] [--cols 8] [--thumb-w 240]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def parse_name(path):
    """Split ``<frame>_<camera>.png`` into its two numeric parts."""
    stem = path.stem
    frame, _, camera = stem.partition('_')
    return int(frame), int(camera)


def build_grid(paths, cols, thumb_w, label_h, title):
    """Lay the images out in a labelled grid; returns the sheet."""
    first = Image.open(paths[0])
    ratio = first.height / first.width
    thumb_h = int(round(thumb_w * ratio))
    rows = (len(paths) + cols - 1) // cols
    title_h = 30
    pad = 4
    sheet_w = cols * (thumb_w + pad) + pad
    sheet_h = title_h + rows * (thumb_h + label_h + pad) + pad
    sheet = Image.new('RGB', (sheet_w, sheet_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(20, 20, 20))
    for index, path in enumerate(paths):
        row, col = divmod(index, cols)
        x = pad + col * (thumb_w + pad)
        y = title_h + pad + row * (thumb_h + label_h + pad)
        image = Image.open(path).convert('RGB').resize((thumb_w, thumb_h), Image.LANCZOS)
        sheet.paste(image, (x, y))
        draw.rectangle([x, y, x + thumb_w - 1, y + thumb_h - 1], outline=(210, 210, 210))
        frame, camera = parse_name(path)
        draw.text((x + 4, y + thumb_h + 3), 'frame %d / cam %02d' % (frame, camera),
                  fill=(20, 20, 20))
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--render-dir', type=Path, required=True)
    ap.add_argument('--gt-dir', type=Path, default=None)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cols', type=int, default=8)
    ap.add_argument('--thumb-w', type=int, default=240)
    ap.add_argument('--label-h', type=int, default=18)
    ap.add_argument('--title', default=None)
    args = ap.parse_args()

    paths = sorted(args.render_dir.glob('*.png'), key=parse_name)
    if not paths:
        raise SystemExit('no rendered images in %s' % args.render_dir)
    title = args.title or ('TaoGS render - %s' % args.render_dir)
    sheet = build_grid(paths, args.cols, args.thumb_w, args.label_h, title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print('render grid: %s  size=%s  images=%d' % (args.out, sheet.size, len(paths)))

    if args.gt_dir is not None:
        gt_paths = [args.gt_dir / p.name for p in paths]
        gt_paths = [p for p in gt_paths if p.is_file()]
        if not gt_paths:
            raise SystemExit('no ground truth images in %s' % args.gt_dir)
        gt_sheet = build_grid(gt_paths, args.cols, args.thumb_w, args.label_h,
                              'Ground truth - %s' % args.gt_dir)
        gt_out = args.out.with_name(args.out.stem + '_gt' + args.out.suffix)
        gt_sheet.save(gt_out)
        print('gt grid: %s  size=%s  images=%d' % (gt_out, gt_sheet.size, len(gt_paths)))


if __name__ == '__main__':
    main()
