#!/usr/bin/env python3
"""Build a review sheet (render vs ground truth) and an mp4 from a rendered run.

Usage:
    python make_preview.py --render-dir <dir> --out <dir> [--video-frames 0 30]
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load(p):
    return Image.open(p).convert("RGB")


def contact_sheet(render_dir, gt_dir, pairs, out_png, thumb_w=560, label_h=26):
    """pairs: list of (filename, caption). Renders a vertical stack of gt|render rows."""
    rows = []
    for name, cap in pairs:
        r = load(render_dir / name)
        g = load(gt_dir / name) if (gt_dir / name).exists() else None
        if g is None:
            g = Image.new("RGB", r.size, (235, 235, 235))
        h = int(r.height * thumb_w / r.width)
        r = r.resize((thumb_w, h), Image.LANCZOS)
        g = g.resize((thumb_w, h), Image.LANCZOS)
        row = Image.new("RGB", (thumb_w * 2 + 8, h), (255, 255, 255))
        row.paste(g, (0, 0))
        row.paste(r, (thumb_w + 8, 0))
        d = ImageDraw.Draw(row)
        d.text((6, 6), "GT (ground truth)", fill=(20, 20, 20))
        d.text((thumb_w + 14, 6), "RENDER (TaoGS)", fill=(20, 20, 20))
        d.text((6, h - 18), cap, fill=(200, 0, 0))
        rows.append(row)

    W = max(r.width for r in rows)
    H = sum(r.height for r in rows) + 8 * (len(rows) - 1)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet.save(out_png)
    return sheet.size


def make_video(render_dir, camera, frame_ids, out_mp4, fps=10):
    """Encode one camera across frames into an mp4."""
    import imageio.v2 as imageio
    frames = []
    for f in frame_ids:
        p = render_dir / f"{f}_{camera}.png"
        if p.exists():
            frames.append(np.asarray(load(p)))
    if not frames:
        return 0, None
    h, w = frames[0].shape[:2]
    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264",
                                quality=8, macro_block_size=None,
                                ffmpeg_log_level="error")
    for arr in frames:
        writer.append_data(arr)
    writer.close()
    return len(frames), (w, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video-frames", type=int, nargs=2, default=None,
                    metavar=("START", "END"))
    ap.add_argument("--video-camera", type=int, default=0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--sheet-pairs", default=None,
                    help="explicit sheet rows as frame:cam,... (e.g. 0:0,10:0,20:0)")
    args = ap.parse_args()

    render_dir = args.render_dir
    gt_dir = render_dir.parent / "gt"
    args.out.mkdir(parents=True, exist_ok=True)

    names = sorted(p.name for p in render_dir.glob("*.png"))
    if not names:
        raise SystemExit(f"no rendered images in {render_dir}")

    # Prefer one frame per camera slot for a spread-out sheet.
    if args.sheet_pairs:
        pairs = []
        for spec in args.sheet_pairs.split(","):
            f, c = spec.split(":")
            name = f"{int(f)}_{int(c)}.png"
            if name in names:
                pairs.append((name, name))
    else:
        pairs = []
        seen_cam = set()
        for n in names:
            cam = n.split("_")[1].split(".")[0]
            if cam in seen_cam:
                continue
            seen_cam.add(cam)
            pairs.append((n, n))
            if len(pairs) >= 4:
                break
    if not pairs:
        raise SystemExit("no sheet pairs resolved")
    sheet = args.out / "review_sheet.png"
    size = contact_sheet(render_dir, gt_dir, pairs, sheet)
    print(f"review sheet: {sheet}  size={size}", flush=True)

    meta = render_dir.parent / "manifest.json"
    if meta.exists():
        print("manifest:", json.loads(meta.read_text()), flush=True)

    if args.video_frames:
        s, e = args.video_frames
        n, size = make_video(render_dir, args.video_camera, range(s, e),
                             args.out / f"camera{args.video_camera}.mp4", args.fps)
        print(f"video: {args.out}/camera{args.video_camera}.mp4  frames={n} size={size}", flush=True)


if __name__ == "__main__":
    main()
