"""Side-by-side: DualGS vs TaoGS on the same source frame (lilang 870).

Both reconstructions cover source frame 870 (DualGS renders it with a
portrait crop of camera 1, TaoGS with the full 1920x1080 camera views), so the
frames are not pixel aligned.  The comparison is therefore about the *material*
of the artefact: how much of the bright fabric turned magenta.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'output/huangmeixi_870_999/diagnostics/green_channel')

DUAL = ('/hpc2hdd/home/ntang745/workspace/DualGS/renders/'
        'lilang_new_front_p34_870_1000/frames/00870.png')
TAO = os.path.join(REPO, 'output/huangmeixi_870_999/render_870_999/render/0_3.png')
TAO0 = os.path.join(REPO, 'output/huangmeixi_870_999/render_870_999/render/0_0.png')


def magenta_stats(path, label):
    im = np.asarray(Image.open(path).convert('RGB')).astype(np.float64)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(axis=2)
    mn = im.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0.0)
    subject = mn < 250
    bright = subject & (mn >= 170)
    mag = bright & (g < 90) & (r > 140) & (b > 100)
    hard = subject & (g < 40) & (r > 150) & (b > 120)
    print('%-34s 尺寸 %s | 主体 %.1f%% | 亮布料 %.1f%% | 其中品红 %.2f%% | 硬品红(占主体) %.2f%%' % (
        label, '%dx%d' % (im.shape[1], im.shape[0]),
        100 * subject.mean(), 100 * bright.mean(),
        100 * mag.sum() / max(bright.sum(), 1),
        100 * hard.sum() / max(subject.sum(), 1)))
    return im


def main():
    os.makedirs(OUT, exist_ok=True)
    a = magenta_stats(DUAL, 'DualGS 帧870 (cam1 竖切)')
    b = magenta_stats(TAO, 'TaoGS 帧0 cam3 (特写)')
    c = magenta_stats(TAO0, 'TaoGS 帧0 cam0 (广角)')

    h = 560
    tiles = []
    for im, t in ((a, 'DualGS 帧870 渲染'), (b, 'TaoGS 帧0 cam3 渲染'),
                  (c, 'TaoGS 帧0 cam0 渲染')):
        p = Image.fromarray(im.astype(np.uint8))
        p = p.resize((int(p.width * h / p.height), h))
        tiles.append((t, p))
    W = sum(t[1].width + 12 for t in tiles)
    sheet = Image.new('RGB', (W, h + 26), 'white')
    dr = ImageDraw.Draw(sheet)
    x = 0
    for t, p in tiles:
        dr.text((x + 4, 6), t, fill='black')
        sheet.paste(p, (x, 24))
        x += p.width + 12
    sheet.save('%s/dualgs_vs_taogs_frame870.png' % OUT)
    print('saved %s/dualgs_vs_taogs_frame870.png' % OUT)


if __name__ == '__main__':
    main()
