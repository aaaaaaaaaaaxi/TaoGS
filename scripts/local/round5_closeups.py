#!/usr/bin/env python3
"""Native-resolution close-ups for round 5.

The montage shrinks every cell to 420 px, which throws away exactly the
detail that matters for the two complaints: the face hole at frame 0 and the
magenta on the white sleeve.  This writes two sheets at 1:1 pixels:

  face.png   frame 0, camera 3 (the 22.4 deg lens) -- GT, control, grey
  sleeve.png frame 9, camera 0 -- GT and grey, around the sleeve that turns
             magenta as the frames pile up

The crop box is derived from the ground truth so that every panel shows
exactly the same pixels.
"""
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAY = os.path.join(REPO, "output/lilang_870_880_white_grayonly/render")
CTRL = os.path.join(REPO, "output/lilang_870_880_white/render_control")
OUT = os.path.join(REPO, "output/lilang_870_880_white_grayonly/final_preview")

LABEL_H = 26
PAD = 10


def load(root, kind, frame, cam):
    p = os.path.join(root, kind, "%d_%d.png" % (frame, cam))
    return Image.open(p).convert("RGB") if os.path.exists(p) else None


def foreground_bbox(img):
    """Bounding box of the non-white subject in the ground truth."""
    a = np.asarray(img, np.uint8)
    fg = a.min(axis=2) < 245
    if not fg.any():
        return None
    ys, xs = np.where(fg)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def face_box(img, pad_px):
    """Bounding box of the face, found by skin tone in the upper half.

    The largest connected skin blob is the face; the hands and the collar
    form smaller ones and are ignored.
    """
    a = np.asarray(img, np.float64)
    h = a.shape[0]
    top = a[: int(h * 0.75)]
    r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
    skin = (r > 135) & (r > g + 12) & (r > b + 8) & (g > 55) & (g < 200)
    if not skin.any():
        return None
    labels, n = ndi.label(skin)
    if n == 0:
        return None
    sizes = ndi.sum(skin, labels, range(1, n + 1))
    biggest = int(np.argmax(sizes)) + 1
    ys, xs = np.where(labels == biggest)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return (max(0, x0 - pad_px), max(0, y0 - pad_px),
            min(img.width, x1 + pad_px), min(img.height, y1 + pad_px))


def crop_box(img, top_frac, pad_px):
    bb = foreground_bbox(img)
    if bb is None:
        w, h = img.size
        return 0, 0, w, h
    x0, y0, x1, y1 = bb
    cy1 = int(y0 + (y1 - y0) * top_frac)
    return (max(0, x0 - pad_px), max(0, y0 - pad_px),
            min(img.width, x1 + pad_px), min(img.height, cy1 + pad_px))


def panel(img, box, label, zoom=1):
    c = img.crop(box)
    if zoom > 1:
        c = c.resize((c.width * zoom, c.height * zoom), Image.LANCZOS)
    canvas = Image.new("RGB", (c.width, c.height + LABEL_H), "white")
    canvas.paste(c, (0, LABEL_H))
    ImageDraw.Draw(canvas).text((5, 7), label, fill="black")
    return canvas


def stack(panels):
    w = max(p.width for p in panels)
    h = sum(p.height for p in panels) + PAD * (len(panels) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for p in panels:
        out.paste(p, (0, y))
        y += p.height + PAD
    return out


def build(name, frame, cam, top_frac, pad_px, sources, note="", face=False, zoom=1):
    gt = load(GRAY, "gt", frame, cam)
    if gt is None:
        print("no GT for %d_%d" % (frame, cam))
        return
    box = face_box(gt, pad_px) if face else crop_box(gt, top_frac, pad_px)
    if box is None:
        box = crop_box(gt, top_frac, pad_px)
    panels = []
    for root, kind, label in sources:
        img = load(root, kind, frame, cam)
        if img is None:
            print("skip %s %d_%d" % (kind, frame, cam))
            continue
        panels.append(panel(img, box, label, zoom))
    if not panels:
        return
    out = stack(panels)
    path = os.path.join(OUT, name)
    out.save(path)
    print("wrote %s  %dx%d  crop=%s" % (path, out.width, out.height, box))


def main():
    # --- frame 0, camera 3: the face that the upstream code loses
    build(
        "closeup_face_f0_cam3.png", 0, 3, 0.42, 20,
        [
            (GRAY, "gt", "GT  frame 0  camera 3"),
            (CTRL, "render", "control: original code, colour from source pixel"),
            (GRAY, "render", "grey initialisation (same code, one change)"),
        ],
    )

    # --- frame 0, camera 3, face only: the sharpest look at the hole
    build(
        "closeup_faceonly_f0_cam3.png", 0, 3, 0.42, 25,
        [
            (GRAY, "gt", "GT  frame 0  camera 3"),
            (CTRL, "render", "control: original code, colour from source pixel"),
            (GRAY, "render", "grey initialisation (same code, one change)"),
        ],
        face=True,
        zoom=3,
    )

    # --- frame 0, camera 0: the wide lens, where the patches opened holes
    build(
        "closeup_f0_cam0.png", 0, 0, 0.40, 20,
        [
            (GRAY, "gt", "GT  frame 0  camera 0"),
            (CTRL, "render", "control: original code, colour from source pixel"),
            (GRAY, "render", "grey initialisation (same code, one change)"),
        ],
    )

    # --- frame 9, camera 0: the white sleeve that turns magenta
    build(
        "closeup_sleeve_f9_cam0.png", 9, 0, 1.0, 10,
        [
            (GRAY, "gt", "GT  frame 9  camera 0"),
            (GRAY, "render", "grey initialisation, frame 9 (magenta has piled up)"),
        ],
    )


if __name__ == "__main__":
    main()
