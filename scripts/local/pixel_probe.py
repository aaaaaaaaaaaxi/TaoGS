"""Print the actual pixel colours of a rectangle in a render and in the GT."""
import sys

import numpy as np
from PIL import Image

R = ('/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/'
     'huangmeixi_870_999/render_870_999')

fr = int(sys.argv[1])
cam = int(sys.argv[2])
x0, y0, x1, y1 = [int(v) for v in sys.argv[3:7]]

gt = np.asarray(Image.open('%s/gt/%d_%d.png' % (R, fr, cam)).convert('RGB')).astype(np.float64)
rd = np.asarray(Image.open('%s/render/%d_%d.png' % (R, fr, cam)).convert('RGB')).astype(np.float64)

sl = np.s_[y0:y1, x0:x1]
for name, im in (('GT', gt), ('渲染', rd)):
    p = im[sl].reshape(-1, 3)
    print('%-4s R 中位 %6.1f  G 中位 %6.1f  B 中位 %6.1f | R>150 %.1f%%  G<40 %.1f%%  B>120 %.1f%%' % (
        name, np.median(p[:, 0]), np.median(p[:, 1]), np.median(p[:, 2]),
        100 * float((p[:, 0] > 150).mean()),
        100 * float((p[:, 1] < 40).mean()),
        100 * float((p[:, 2] > 120).mean())))

# 该矩形内最常见的颜色（量化到 16 级）
q = (rd[sl].reshape(-1, 3) // 16).astype(np.int32)
key = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
u, c = np.unique(key, return_counts=True)
order = np.argsort(-c)[:6]
print('渲染里最常见的颜色 (16级量化):')
for i in order:
    k = u[i]
    print('   RGB≈(%3d,%3d,%3d)  占 %5.1f%%' % (
        (k // 256) * 16, ((k // 16) % 16) * 16, (k % 16) * 16,
        100.0 * c[i] / len(key)))
