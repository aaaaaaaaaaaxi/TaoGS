#!/usr/bin/env python3
"""CPU splat of several runs at the same frame / camera, side by side.

splat_gaussians.py does the same thing but takes the camera from the
``cameras.json`` that training writes -- which is NOT the camera render.py
uses, and the two disagree by 0.14 m, enough to move the projection by
several hundred pixels.  This version takes the camera straight from
``render_cam.load_render_cameras`` (the prepared transforms.json, stage 2),
so the splat lands exactly where the renderer puts it.

For every Gaussian the 3D covariance ellipsoid is projected to 2D and
rasterised with a hard z-buffer: the nearest Gaussian with alpha > 0.03
owns the pixel and paints its DC colour.  No alpha compositing and no
view-dependent SH, so the picture is the *geometry* of the model, not its
appearance -- which is exactly what this diagnostic is for.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_gaussians import read_ply, sigmoid  # noqa: E402
from render_cam import load_render_cameras, project  # noqa: E402

SH_C0 = 0.28209479177387814
LABEL_H = 26
PAD = 10


def quat_to_rot(q):
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    s = 2.0 / max(n, 1e-12)
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([
        [1 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1 - (xx + yy)],
    ])


def splat(ply_path, cam, H=1080, W=1920):
    d = read_ply(ply_path)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1)
    rgb = np.clip(np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], axis=1)
                  * SH_C0 + 0.5, 0.0, 1.0)
    opa = sigmoid(d["opacity"])
    scl = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], axis=1))
    rot = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], axis=1)

    u, v, z = project(xyz, cam)
    idx = np.nonzero(np.isfinite(u) & np.isfinite(v) & (z > 1e-6))[0]

    zbuf = np.full((H, W), np.inf)
    owner = np.full((H, W), -1, np.int64)

    fx, fy = cam["fx"], cam["fy"]
    for i in idx:
        R = quat_to_rot(rot[i])
        M = np.diag(scl[i]) @ R
        cov3 = M @ M.T
        J = np.array([[fx / z[i], 0.0, -fx * (xyz[i])[0] / z[i] ** 2],
                      [0.0, fy / z[i], -fy * (xyz[i])[1] / z[i] ** 2]])
        cov2 = J @ cov3 @ J.T
        cov2 += np.eye(2) * 0.3
        try:
            inv = np.linalg.inv(cov2)
        except np.linalg.LinAlgError:
            continue
        if np.linalg.det(cov2) <= 0:
            continue
        rad = int(np.ceil(3.0 * np.sqrt(max(np.linalg.eigvalsh(cov2).max(), 1e-9))))
        u0, v0 = int(round(u[i])), int(round(v[i]))
        x0, x1 = max(u0 - rad, 0), min(u0 + rad + 1, W)
        y0, y1 = max(v0 - rad, 0), min(v0 + rad + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1) + 0.5
        ys = np.arange(y0, y1) + 0.5
        dx = (xs - u[i])[None, :]
        dy = (ys - v[i])[:, None]
        e = (inv[0, 0] * dx ** 2 + (inv[0, 1] + inv[1, 0]) * dx * dy
             + inv[1, 1] * dy ** 2)
        alpha = np.clip(opa[i] * np.exp(-0.5 * e), 0, 1)
        sub = zbuf[y0:y1, x0:x1]
        upd = (alpha > 0.03) & (z[i] < sub)
        sub[upd] = z[i]
        owner[y0:y1, x0:x1][upd] = i

    img = np.ones((H, W, 3), np.float64)
    has = owner >= 0
    img[has] = rgb[owner[has]]
    return img, owner, has.mean()


def panel(img, label):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    canvas = Image.new("RGB", (im.width, im.height + LABEL_H), "white")
    canvas.paste(im, (0, LABEL_H))
    ImageDraw.Draw(canvas).text((5, 7), label, fill="black")
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label=ckt_dir:prepared_dir:render_dir")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--camera", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for spec in args.run:
        label, rest = spec.split("=", 1)
        ckt, prepared, render_dir = rest.split(":")
        cams = load_render_cameras(prepared, stage=2)
        cam = cams[args.camera]
        ply = os.path.join(ckt, "point_cloud_%d.ply" % args.frame)
        img, owner, cov = splat(ply, cam)
        print("%-22s %s  覆盖 %.1f%% 像素" % (label, ply, 100.0 * cov))

        for kind, tag in (("gt", "GT"), ("render", "RENDER")):
            p = os.path.join(render_dir, kind, "%d_%d.png" % (args.frame, args.camera))
            if os.path.exists(p):
                rows.append(panel(np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.0,
                                  "%s  %s  f%d cam%d" % (label, tag, args.frame, args.camera)))
        rows.append(panel(img, "%s  CPU splat  f%d cam%d" % (label, args.frame, args.camera)))

    w = max(r.width for r in rows)
    h = sum(r.height for r in rows) + PAD * (len(rows) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + PAD
    out.save(args.out)
    print("wrote %s  %dx%d" % (args.out, out.width, out.height))


if __name__ == "__main__":
    main()
