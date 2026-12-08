#!/usr/bin/env python3
"""Encode front-camera videos from a rendered TaoGS run as H.264 MP4.

Why this script exists
----------------------
OpenCV's ``cv2.VideoWriter_fourcc(*'mp4v')`` writes MPEG-4 Part 2, not
H.264.  Chromium-based players -- which is what the desktop app uses to
play inline media -- support H.264/AVC in MP4, but essentially not
MPEG-4 Part 2, so an ``mp4v`` file loads as an empty or black frame.
The imageio-ffmpeg build that ships with the ``taogs`` environment bundles a
static ffmpeg with libx264, so encoding through imageio produces a real
``avc1`` stream that plays everywhere.

The frame count of a short sequence is also a problem: ten frames at
29.97 fps is a third of a second, which is a flash rather than a video.
Two frame rates are therefore written: ``--fps`` for a watchable speed
(default 6 fps, ten frames = 1.7 s) and ``--fps-accurate`` for the
timing-accurate version (29.97 fps).

Usage:
    python encode_front_videos.py --render-dir <dir> --frames 10 \
        --cameras 11 8 [--fps 6] [--fps-accurate 29.97]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def read_frame(path):
    return np.asarray(Image.open(path).convert('RGB'))


def encode(paths, out_path, fps, quality=8):
    """Write the frames to an H.264 MP4.  Returns (frames, size)."""
    import imageio.v2 as imageio

    frames = [read_frame(path) for path in paths]
    if not frames:
        raise ValueError('no frames to encode')
    writer = imageio.get_writer(str(out_path), fps=fps, codec='libx264',
                                quality=quality, macro_block_size=None,
                                ffmpeg_log_level='error')
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    return len(frames), frames[0].shape[1], frames[0].shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--render-dir', type=Path, required=True,
                    help='run render root; holds render/ and gt/')
    ap.add_argument('--frames', type=int, required=True)
    ap.add_argument('--cameras', type=int, nargs='+', required=True)
    ap.add_argument('--fps', type=float, default=6.0,
                    help='watchable frame rate for the main video')
    ap.add_argument('--fps-accurate', type=float, default=29.97,
                    help='timing-accurate frame rate for the extra video')
    ap.add_argument('--quality', type=int, default=8)
    args = ap.parse_args()

    render_root = args.render_dir
    for cam in args.cameras:
        render_paths = [render_root / 'render' / f'{f}_{cam}.png'
                        for f in range(args.frames)]
        gt_paths = [render_root / 'gt' / f'{f}_{cam}.png'
                    for f in range(args.frames)]
        missing = [p.name for p in render_paths + gt_paths if not p.exists()]
        if missing:
            raise SystemExit(f'camera {cam}: missing frames {missing}')

        main_video = render_root / f'front_cam{cam}.mp4'
        n, w, h = encode(render_paths, main_video, args.fps, args.quality)
        print(f'video : {main_video}  {w}x{h}  {args.fps} fps  {n} frames  (H.264)')

        gt_video = render_root / f'front_cam{cam}_gt.mp4'
        n, w, h = encode(gt_paths, gt_video, args.fps, args.quality)
        print(f'gt    : {gt_video}  {w}x{h}  {args.fps} fps  {n} frames  (H.264)')

        acc_video = render_root / f'front_cam{cam}_accurate.mp4'
        n, w, h = encode(render_paths, acc_video, args.fps_accurate, args.quality)
        print(f'accur : {acc_video}  {w}x{h}  {args.fps_accurate} fps  {n} frames  (H.264)')


if __name__ == '__main__':
    main()
