#!/usr/bin/env python
"""Background-matte every frame with BackgroundMattingV2.

The model is loaded once and then run over every camera of every frame, which
avoids paying the ~8 s model-load cost per frame.  The output is an RGBA PNG
whose alpha channel is the foreground matte; keeping the alpha (instead of
compositing onto white here) is what lets the TaoGS loader treat the sequence
as a native alpha sequence.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import magic2_common as cfg

BMV2 = str(cfg.BMV2)
sys.path.insert(0, BMV2)
from model import MattingRefine  # noqa: E402

PNG_ARGS = [cv2.IMWRITE_PNG_COMPRESSION, 1]


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_tensor(images):
    """HWC uint8 -> CHW float in [0,1]; a leading batch axis is preserved."""
    tensor = torch.from_numpy(images)
    if tensor.dim() == 3:
        tensor = tensor.permute(2, 0, 1)
    else:
        tensor = tensor.permute(0, 3, 1, 2)
    return tensor.contiguous().float().div_(255.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--frames", type=int, default=cfg.TOTAL_FRAMES)
    parser.add_argument("--cameras", type=int, default=0,
                        help="limit the number of cameras (0 = all); used for smoke tests")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--writers", type=int, default=12,
                        help="parallel PNG writers")
    parser.add_argument("--readers", type=int, default=8,
                        help="parallel source decoders")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("matting requires a GPU")
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    model = MattingRefine("resnet50", 0.25, "sampling", 80_000, 0.7, 3)
    model = model.to(device).eval()
    model.load_state_dict(torch.load(cfg.BMV2_CKPT, map_location=device), strict=False)

    names = cfg.camera_names()
    if args.cameras:
        names = names[:args.cameras]
    plates = {name: read_rgb(cfg.BG / name) for name in names}
    print(f"matting {len(names)} cameras x {args.frames} frames", flush=True)

    # PNG encoding of a 4K RGBA frame takes ~1.2 s, so writing the 79 cameras of
    # a frame serially costs more than the GPU inference itself.  OpenCV
    # releases the GIL, so a thread pool overlaps the encoding with the next
    # batch.  Writes go through a temporary file so an interrupted run never
    # leaves a half-written PNG behind.
    def write_png(target, bgra):
        temporary = target.with_suffix(".tmp.png")
        if not cv2.imwrite(str(temporary), bgra, PNG_ARGS):
            raise OSError(f"cannot write {temporary}")
        os.replace(temporary, target)

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.writers + args.readers) as pool:
        for frame in range(args.frames):
            target_dir = cfg.COM / str(frame)
            pending = [name for name in names
                       if not cfg.png_is_complete(target_dir / name)]
            if not pending:
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
            writes = []
            offset = 0
            while offset < len(pending):
                chunk = pending[offset:offset + args.batch_size]
                # Decoding the 4K source PNGs costs ~0.43 s each, so they are
                # read in parallel as well; otherwise the serial reads alone
                # would dominate the frame time.
                reads = [pool.submit(read_rgb, cfg.RAW / str(frame) / f"{int(Path(n).stem)}.png")
                         for n in chunk]
                sources = np.stack([read.result() for read in reads])
                backgrounds = np.stack([plates[n] for n in chunk])
                src = to_tensor(sources).to(device, non_blocking=True)
                bgr = to_tensor(backgrounds).to(device, non_blocking=True)
                try:
                    with torch.inference_mode():
                        pha, fgr, _, _, _, _ = model(src, bgr)
                except torch.cuda.OutOfMemoryError:
                    # A 4K batch can exceed the card; drop to single images.
                    del src, bgr
                    torch.cuda.empty_cache()
                    if args.batch_size == 1:
                        raise
                    print(f"  OOM at batch {args.batch_size}, retrying with 1", flush=True)
                    args.batch_size = 1
                    torch.cuda.empty_cache()
                    continue
                pha_u8 = (pha[:, 0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                fgr_u8 = (fgr.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                for index, name in enumerate(chunk):
                    rgba = np.dstack([fgr_u8[index].transpose(1, 2, 0), pha_u8[index]])
                    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
                    writes.append(pool.submit(write_png, target_dir / name, bgra))
                offset += len(chunk)
                del src, bgr, pha, fgr
            for write in writes:
                write.result()
            if frame % 5 == 0 or frame == args.frames - 1:
                elapsed = time.time() - started
                rate = elapsed / max(frame + 1, 1)
                print(f"  frame {frame + 1}/{args.frames}  {elapsed / 60:.1f} min  "
                      f"{rate:.1f} s/frame  eta {(args.frames - frame - 1) * rate / 60:.1f} min",
                      flush=True)
    print("matting done", flush=True)


if __name__ == "__main__":
    main()
