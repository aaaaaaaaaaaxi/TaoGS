"""How close to the 3DGS clamp boundary do the initial Gaussians start?

The rasteriser clamps a channel at zero, i.e. ``0.5 + SH_C0 * f_dc <= 0``,
which corresponds to ``f_dc <= -0.5 / SH_C0 = -1.772453850905516``.  A point that
starts exactly on that boundary has no gradient room left in the dark
direction: the first optimisation step that pushes it over kills the gradient
for that channel permanently.

This script reports, for each initialisation, the distance of each green
channel to the boundary.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply  # noqa: E402

SH_C0 = 0.28209479177387814
BOUND = -0.5 / SH_C0


def report(path, label):
    if not os.path.exists(path):
        print("   %-34s 缺失" % label)
        return
    d = read_ply(path)
    n = len(d["x"])
    rgb = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1) * SH_C0 + 0.5
    g = rgb[:, 1]
    margin = g - 0.0            # distance of the rendered green above zero
    fd = (g - 0.5) / SH_C0
    print("   %-34s 点数 %6d | 渲染绿中位 %8.4f | 绿<=0 %6.2f%% | 距边界<=0.01 %6.2f%% | "
          "距边界<=0.05 %6.2f%%" % (
              label, n, float(np.median(g)),
              100 * float((g <= 0).mean()),
              100 * float((margin <= 0.01).mean()),
              100 * float((margin <= 0.05).mean())))
    # how many sit exactly on the boundary (i.e. source pixel was pure green-zero)
    print("        f_dc(G) 中位 %8.4f   边界 %8.4f   贴边(|f_dc-边界|<=0.005) %6.2f%%" % (
        float(np.median(fd)), BOUND,
        100 * float((np.abs(fd - BOUND) <= 0.005).mean())))


def report_colmap(path, label):
    """points3d.ply in the COLMAP layout: xyz + rgb bytes."""
    if not os.path.exists(path):
        print("   %-34s 缺失" % label)
        return
    with open(path, 'rb') as fh:
        hdr = b''
        while not hdr.endswith(b'end_header\n'):
            hdr += fh.read(1)
        n = int([l for l in hdr.split(b'\n') if l.startswith(b'element vertex')][0].split()[-1])
        dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                       ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'),
                       ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
        a = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt)
    g = a['g'].astype(np.float64) / 255.0
    fd = (g - 0.5) / SH_C0
    print("   %-34s 点数 %6d | 渲染绿中位 %8.4f | 绿<=0 %6.2f%% | 距边界<=0.01 %6.2f%% | "
          "距边界<=0.05 %6.2f%%" % (
              label, n, float(np.median(g)),
              100 * float((g <= 0).mean()),
              100 * float((g <= 0.01).mean()),
              100 * float((g <= 0.05).mean())))
    print("        f_dc(G) 中位 %8.4f   边界 %8.4f   贴边(|f_dc-边界|<=0.005) %6.2f%%" % (
        float(np.median(fd)), BOUND,
        100 * float((np.abs(fd - BOUND) <= 0.005).mean())))


def main():
    base = '/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS'
    dual = ('/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/'
            'segments/huangmeixi_870_880')
    print("== 初始点云的颜色起点")
    report_colmap('/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/'
                  'Video_20260728_344_lilang_new/points3d.ply',
                  "共享 points3d.ply (DualGS 直接用)")
    report(base + '/output/huangmeixi_870_999/run_870_999/motion/track/'
           'edgs_init/dense_point_cloud_0.ply', "TaoGS EDGS dense")
    report(base + '/output/huangmeixi_870_999/run_870_999/motion/track/'
           'edgs_init/point_cloud_0.ply', "TaoGS EDGS+FPS 种子")
    print("== 训练后")
    report(base + '/output/huangmeixi_870_999/run_870_999/motion/track/ckt/'
           'point_cloud_0.ply', "TaoGS 运动帧0")
    report(dual + '/track/ckt/point_cloud_870.ply', "DualGS 运动帧870")
    report(base + '/output/huangmeixi_870_999/run_870_999/appearance/ckt/'
           'point_cloud_0.ply', "TaoGS 外观帧0")
    report(dual + '/ckt/point_cloud_870.ply', "DualGS 外观帧870")


if __name__ == '__main__':
    main()
