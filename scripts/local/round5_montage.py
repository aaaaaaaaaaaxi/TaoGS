#!/usr/bin/env python3
"""Montage for round 5: original code + grey initialisation.

Two panels:

  left  -- the frame-0 collapse, camera 3 (the narrow 22.4 deg lens where the
            upstream code loses the face): control (colour from the source
            pixel) against the grey-initialised run.
  right -- the temporal drift of the magenta artefact in the grey run,
            camera 0, frames 0..9, one image per frame.
"""
import os

from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAY = os.path.join(REPO, "output/lilang_870_880_white_grayonly/render")
CTRL = os.path.join(REPO, "output/lilang_870_880_white/render_control")
OUT = os.path.join(REPO, "output/lilang_870_880_white_grayonly/final_preview")

CELL_W = 420
PAD = 8
LABEL_H = 22


def cell(path, label):
    im = Image.open(path).convert("RGB")
    h = int(im.height * CELL_W / im.width)
    im = im.resize((CELL_W, h), Image.LANCZOS)
    canvas = Image.new("RGB", (CELL_W, h + LABEL_H), "white")
    canvas.paste(im, (0, LABEL_H))
    d = ImageDraw.Draw(canvas)
    d.text((4, 5), label, fill="black")
    return canvas


def row(cells):
    h = max(c.height for c in cells)
    out = Image.new("RGB", (sum(c.width for c in cells) + PAD * (len(cells) - 1), h), "white")
    x = 0
    for c in cells:
        out.paste(c, (x, 0))
        x += c.width + PAD
    return out


def main():
    panels = []

    # ---- panel 1: the frame-0 collapse on camera 3
    cells = []
    for frame in (0, 1, 3):
        for root, tag in ((CTRL, "control (source-pixel colour)"),
                          (GRAY, "grey initialisation")):
            p = os.path.join(root, "render", "%d_3.png" % frame)
            if not os.path.exists(p):
                continue
            cells.append(cell(p, "f%d cam3  %s" % (frame, tag)))
        g = os.path.join(GRAY, "gt", "%d_3.png" % frame)
        if os.path.exists(g):
            cells.append(cell(g, "f%d cam3  GT" % frame))
    panels.append(row(cells))

    # ---- panel 2: magenta growth over the ten frames, camera 0
    cells = []
    for frame in range(10):
        p = os.path.join(GRAY, "render", "%d_0.png" % frame)
        if os.path.exists(p):
            cells.append(cell(p, "grey init  f%d cam0" % frame))
    panels.append(row(cells))

    # ---- panel 3: the same ten frames, camera 3
    cells = []
    for frame in range(10):
        p = os.path.join(GRAY, "render", "%d_3.png" % frame)
        if os.path.exists(p):
            cells.append(cell(p, "grey init  f%d cam3" % frame))
    panels.append(row(cells))

    w = max(p.width for p in panels)
    h = sum(p.height for p in panels) + PAD * (len(panels) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for p in panels:
        out.paste(p, (0, y))
        y += p.height + PAD

    path = os.path.join(OUT, "round5_montage.png")
    out.save(path)
    print("wrote %s  %dx%d" % (path, out.width, out.height))


if __name__ == "__main__":
    main()
