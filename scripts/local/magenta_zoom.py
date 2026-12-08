"""Zoom in on the brightest magenta region of one rendered frame."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

R = '/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/huangmeixi_870_999/render_870_999'
SRC = ('/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/'
       'Video_20260728_344_lilang_new')
OUT = ('/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/'
       'huangmeixi_870_999/diagnostics/green_channel')


def densest(mag, k=96, step=16):
    mg = mag.astype(np.float32)
    integ = np.cumsum(np.cumsum(mg, 0), 1)
    integ = np.pad(integ, ((1, 0), (1, 0)))
    best, bs = (0, 0), -1.0
    for y in range(0, mag.shape[0] - k, step):
        for x in range(0, mag.shape[1] - k, step):
            s = integ[y + k, x + k] - integ[y, x + k] - integ[y + k, x] + integ[y, x]
            if s > bs:
                bs, best = s, (x, y)
    return best, bs


def main():
    fr = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    cam = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    src_frame = int(sys.argv[3]) if len(sys.argv) > 3 else 880
    os.makedirs(OUT, exist_ok=True)

    gt = Image.open('%s/gt/%d_%d.png' % (R, fr, cam)).convert('RGB')
    rd = Image.open('%s/render/%d_%d.png' % (R, fr, cam)).convert('RGB')
    g = np.asarray(gt).astype(np.float64)
    r = np.asarray(rd).astype(np.float64)
    cloth = (g.min(axis=2) < 250) & (g.min(axis=2) >= 170)
    mag = cloth & (r[:, :, 1] < g[:, :, 1] - 30)

    k = 96
    (x0, y0), cnt = densest(mag, k)
    box = (x0, y0, x0 + k, y0 + k)
    print('frame%d cam%d 品红最密集窗口 x=%d y=%d  %d px (占全部品红 %.1f%%)' %
          (fr, cam, x0, y0, cnt, 100.0 * cnt / max(mag.sum(), 1)))

    src = Image.open('%s/%d/%02d.png' % (SRC, src_frame, cam)).convert('RGB')
    sbox = (x0 * 4096 // 1920, y0 * 3000 // 1080,
            (x0 + k) * 4096 // 1920, (y0 + k) * 3000 // 1080)

    panels = [
        ('源数据 帧%d cam%d (4096x3000 原生)' % (src_frame, cam), src.crop(sbox)),
        ('GT 帧%d cam%d (1920x1080)' % (fr, cam), gt.crop(box).resize((192, 192), Image.NEAREST)),
        ('渲染 帧%d cam%d (1920x1080)' % (fr, cam), rd.crop(box).resize((192, 192), Image.NEAREST)),
    ]
    W = max(p[1].width for p in panels)
    H = sum(p[1].height + 26 for p in panels)
    sheet = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(sheet)
    y = 0
    for t, im in panels:
        dr.text((4, y + 6), t, fill='black')
        sheet.paste(im, (0, y + 24))
        y += im.height + 26
    sheet.save('%s/magenta_zoom_frame%d_cam%d.png' % (OUT, fr, cam))

    full = [('GT 帧%d cam%d' % (fr, cam), gt.resize((640, 360))),
            ('渲染 帧%d cam%d' % (fr, cam), rd.resize((640, 360)))]
    fig = Image.new('RGB', (1300, 390), 'white')
    d = ImageDraw.Draw(fig)
    x = 0
    for t, im in full:
        d.text((x + 4, 4), t, fill='black')
        fig.paste(im, (x, 24))
        x += 655
    fig.save('%s/frame%d_cam%d_gt_vs_render.png' % (OUT, fr, cam))
    print('saved to', OUT)


if __name__ == '__main__':
    main()
