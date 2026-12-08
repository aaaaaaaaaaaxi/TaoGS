#!/usr/bin/env python
"""Physical diagnosis of the EDGS reprojection-error gate.

For every (source, neighbour) pair this probe measures, in one pass:

  * how many candidates survive the foreground mask,
  * how many survive the reprojection gate at a ladder of thresholds
    (0.001 ... 0.1 NDC), so the threshold sensitivity can be plotted
    without re-running the model,
  * the angular parallax of every triangulated candidate -- the angle
    between the two viewing rays that meet at the triangulated 3D point,
  * the depth of every candidate.

Those three together test the physical model of the gate:

    reprojection error (pixels)  ~  matching noise / angular parallax
    reprojection error (pixels)  ~  matching noise * depth / baseline

i.e. a pair with a small angular parallax (near-duplicate viewpoints)
cannot pass a tight reprojection gate no matter how good the matching is.

The model is put in eval mode explicitly, matching production (roma_model.match()
starts with self.train(False)).

Usage:
    python scripts/local/probe_edgs_geom.py --dataset lilang --all \
        --transforms <prepared>/transforms.json --images <prepared>/0 \
        --out output/edgs_probe/geom_lilang.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "third_party", "RoMa"))

from utils.graphics_utils import getProjectionMatrix, getWorld2View2  # noqa: E402
from utils.image_utils import foreground_mask  # noqa: E402
from utils.corr_init import (  # noqa: E402
    aggregate_confidences_and_warps,
    extract_keypoints_and_colors,
    k_closest_vectors,
    triangulate_points,
)

FLIP = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])

THRESHOLDS = [0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1]


class FakeCamera:
    """Mirrors scene/cameras.py:Camera for everything utils/corr_init.py uses."""

    def __init__(self, w2c, image, mask, fx, fy, w, h):
        self.w2c = w2c
        self.original_image = image
        self.mask = mask
        self.image_width = w
        self.image_height = h
        self.FoVx = 2 * np.arctan(w / (2 * fx))
        self.FoVy = 2 * np.arctan(h / (2 * fy))
        proj = getProjectionMatrix(znear=0.01, zfar=100.0,
                                   fovX=self.FoVx, fovY=self.FoVy).numpy()
        self.full_proj_transform = torch.tensor((proj @ w2c).T, dtype=torch.float32)
        self.world_view_transform = torch.tensor(w2c.T, dtype=torch.float32)
        self.camera_center = torch.tensor(np.linalg.inv(w2c)[:3, 3], dtype=torch.float32)


def build_cameras(transforms_path, image_dir):
    frames = json.load(open(transforms_path))["frames"]
    cams = []
    for frame in frames:
        matrix = np.linalg.inv(np.matmul(np.array(frame["transform_matrix"]), FLIP))
        w2c = getWorld2View2(matrix[:3, :3].T, matrix[:3, 3])
        path = os.path.join(image_dir, frame["file_path"])
        pil = Image.open(path)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        pil = pil.resize((int(frame["w"]), int(frame["h"])), Image.LANCZOS)
        arr = np.asarray(pil)
        mask = foreground_mask(arr)
        image = torch.tensor(arr.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        cams.append(FakeCamera(w2c, image, mask,
                                frame["fl_x"], frame["fl_y"], frame["w"], frame["h"]))
    return cams


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--matches-per-ref", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--pair-mode", default="nn", choices=["nn", "cross"],
        help="nn: production nearest neighbour (k_closest_vectors). "
             "cross: nearest camera whose azimuth differs by more than 20 deg, "
             "i.e. a different post of the rig -- used to test whether the "
             "nearest-neighbour metric is what suppresses the yield.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from romatch import roma_outdoor
    roma = roma_outdoor(device="cuda")
    roma.upsample_preds = False
    roma.symmetric = False
    # Production warms the model up with roma_model.match(), whose first
    # statement is self.train(False).  Mirror that state exactly.
    roma.eval()

    cams = build_cameras(args.transforms, args.images)
    wvts = torch.stack([c.world_view_transform.flatten() for c in cams], axis=0)
    closest = k_closest_vectors(wvts, 1).numpy()

    if args.pair_mode == "cross":
        # azimuth of every camera around the vertical axis, then keep for each
        # source the closest camera whose azimuth is clearly different
        centers = np.stack([c.camera_center.numpy() for c in cams])
        az = np.degrees(np.arctan2(centers[:, 2], centers[:, 0]))
        new_closest = np.zeros_like(closest)
        for i in range(len(cams)):
            d = np.abs(az - az[i])
            d = np.minimum(d, 360.0 - d)
            ok = np.where(d > 20.0)[0]
            if len(ok) == 0:
                new_closest[i, 0] = closest[i, 0]
                continue
            dist = np.linalg.norm(centers[ok] - centers[i], axis=1)
            new_closest[i, 0] = ok[np.argmin(dist)]
        closest = new_closest

    edgs_masks = np.stack([(c.mask == 0).astype(np.uint8) for c in cams])

    sources = list(range(len(cams))) if args.all else [int(s) for s in args.sources.split(",")]
    records = []
    all_err, all_par, all_depth = [], [], []

    for source_idx in sources:
        nn_idx = int(closest[source_idx, 0])
        src, nb = cams[source_idx], cams[nn_idx]

        certainties_max, warps_max, certainties_max_idcs, imA, imB_compound, \
            certainties_all, warps_all = aggregate_confidences_and_warps(
                viewpoint_stack=cams,
                closest_indices=closest,
                roma_model=roma,
                source_idx=source_idx,
                verbose=False,
                output_dict={},
            )

        certainty = certainties_max.clone()
        certainty[certainty > roma.sample_thresh] = 1
        certainty = certainty.reshape(-1)
        H, W = certainties_max.shape

        good_samples = torch.multinomial(
            certainty, num_samples=min(args.matches_per_ref, len(certainty)), replacement=False)
        matches = warps_max.reshape(-1, 4)[good_samples]

        with torch.no_grad():
            kptsA_fg, kptsB_fg, _, _, _ = extract_keypoints_and_colors(
                imA, imB_compound, certainties_max, certainties_max_idcs, matches,
                roma, source_idx=source_idx, neighbor_idx=nn_idx, mask=edgs_masks)

            n = len(kptsA_fg)
            if n:
                X, err1, err2 = triangulate_points(
                    P1=torch.stack([src.full_proj_transform] * n, axis=0),
                    P2=torch.stack([nb.full_proj_transform] * n, axis=0),
                    k1_x=kptsA_fg[:, 0], k1_y=kptsA_fg[:, 1],
                    k2_x=kptsB_fg[:, 0], k2_y=kptsB_fg[:, 1])
                err = np.maximum(err1, err2)

                # angular parallax between the two viewing rays at the 3D point
                P = X[:, :3].detach().cpu().numpy()
                c1 = src.camera_center.numpy()
                c2 = nb.camera_center.numpy()
                r1 = P - c1
                r2 = P - c2
                n1 = np.linalg.norm(r1, axis=1)
                n2 = np.linalg.norm(r2, axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    cosang = (r1 * r2).sum(1) / np.maximum(n1 * n2, 1e-12)
                par = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                depth = n1  # distance from the source camera
                base = float(np.linalg.norm(c1 - c2))

                n_pass = {str(t): int((err < t).sum()) for t in THRESHOLDS}
                q = [0, 10, 25, 50, 75, 90]
                par_q = np.percentile(par, q).round(4).tolist()
                dep_q = np.percentile(depth, q).round(4).tolist()
                err_q = np.percentile(err, q).round(6).tolist()
                # model check: err * parallax should be roughly constant (= matching noise)
                prod = err * np.radians(par)
                prod_q = np.percentile(prod, [25, 50, 75]).round(6).tolist()
                rho = spearman(err, 1.0 / np.maximum(par, 1e-6))
                all_err.append(err)
                all_par.append(par)
                all_depth.append(depth)
            else:
                n_pass = {str(t): 0 for t in THRESHOLDS}
                par_q = dep_q = err_q = prod_q = []
                base = float(np.linalg.norm(src.camera_center.numpy() - nb.camera_center.numpy()))
                rho = float("nan")

        rec = dict(source=source_idx, neighbour=nn_idx, baseline=base,
                   n_sampled=int(len(good_samples)), n_mask_pass=n,
                   n_pass=n_pass,
                   parallax_pct=dict(zip([str(x) for x in q], par_q)),
                   depth_pct=dict(zip([str(x) for x in q], dep_q)),
                   err_pct=dict(zip([str(x) for x in q], err_q)),
                   err_times_parallax_pct=prod_q,
                   spearman_err_vs_inv_parallax=rho)
        records.append(rec)
        print(json.dumps(rec), flush=True)

    if all_err:
        E = np.concatenate(all_err)
        P = np.concatenate(all_par)
        D = np.concatenate(all_depth)
        glob = dict(
            n_total=int(len(E)),
            spearman_err_vs_inv_parallax=spearman(E, 1.0 / np.maximum(P, 1e-6)),
            spearman_err_vs_depth=spearman(E, D),
            spearman_parallax_vs_depth=spearman(P, D),
            median_parallax_deg=float(np.median(P)),
            median_depth=float(np.median(D)),
            err_times_parallax_median=float(np.median(E * np.radians(P))),
        )
    else:
        glob = {}

    summary = dict(dataset=args.dataset, n_cameras=len(cams),
                   matches_per_ref=args.matches_per_ref, pair_mode=args.pair_mode,
                   thresholds=THRESHOLDS, global_stats=glob, records=records)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print("wrote", args.out)
    print(json.dumps(glob, indent=2))


if __name__ == "__main__":
    main()
