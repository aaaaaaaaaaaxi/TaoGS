#!/usr/bin/env python
"""Measure, per (source, neighbour) EDGS pair, where the candidate points are lost.

The production path in utils/corr_init.py drops a candidate at three places:

  1. the 16k correspondence samples are drawn from RoMa's certainty map;
  2. a sample survives only if the matched pixel is foreground in BOTH views;
  3. the triangulated point survives only if the reprojection error is below
     cfg.proj_err_tolerance (0.002 in NDC, i.e. roughly one pixel).

This probe replays the exact same code path for a handful of source views and
reports the count that survives each stage, so the two datasets can be compared
stage by stage instead of only by the final point count.

Usage:
    python scripts/local/probe_edgs_yield.py --dataset lilang --sources 0,4,8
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
from utils.image_utils import BACKGROUND_LEVEL, foreground_mask  # noqa: E402
from utils.corr_init import (  # noqa: E402
    aggregate_confidences_and_warps,
    extract_keypoints_and_colors,
    k_closest_vectors,
    select_best_keypoints_list,
    triangulate_points,
)

FLIP = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])


class FakeCamera:
    """Mirrors scene/cameras.py:Camera for everything utils/corr_init.py uses."""

    def __init__(self, w2c, image, mask, fx, fy, w, h):
        self.w2c = w2c
        self.original_image = image            # (3, H, W) float32 in [0, 1]
        self.mask = mask                      # (H, W) uint8, 255 = foreground
        self.image_width = w
        self.image_height = h
        self.FoVx = 2 * np.arctan(w / (2 * fx))
        self.FoVy = 2 * np.arctan(h / (2 * fy))
        proj = getProjectionMatrix(znear=0.01, zfar=100.0,
                                   fovX=self.FoVx, fovY=self.FoVy).numpy()
        # Camera.full_proj_transform is (proj @ w2c)^T because both operands
        # are stored transposed.
        self.full_proj_transform = torch.tensor((proj @ w2c).T, dtype=torch.float32)
        self.world_view_transform = torch.tensor(w2c.T, dtype=torch.float32)
        self.camera_center = torch.tensor(np.linalg.inv(w2c)[:3, 3], dtype=torch.float32)


def build_cameras(transforms_path, image_dir):
    frames = json.load(open(transforms_path))["frames"]
    cams = []
    for frame in frames:
        matrix = np.linalg.inv(np.matmul(np.array(frame["transform_matrix"]), FLIP))
        # getWorld2View2(R, T) with trans=0, scale=1 reproduces `matrix` exactly.
        w2c = getWorld2View2(matrix[:3, :3].T, matrix[:3, 3])
        path = os.path.join(image_dir, frame["file_path"])
        pil = Image.open(path)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        # stage == 1 of scene/dataset_readers.py keeps 1920x1080 but still runs
        # a LANCZOS resize; reproduce it so the pixels match production.
        pil = pil.resize((int(frame["w"]), int(frame["h"])), Image.LANCZOS)
        arr = np.asarray(pil)
        mask = foreground_mask(arr)
        image = torch.tensor(arr.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        cams.append(FakeCamera(w2c, image, mask,
                                frame["fl_x"], frame["fl_y"], frame["w"], frame["h"]))
    return cams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--sources", default="", help="comma separated source view indices")
    ap.add_argument("--all", action="store_true", help="probe every view")
    ap.add_argument("--matches-per-ref", type=int, default=16000)
    ap.add_argument("--proj-err-tolerance", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.seed >= 0:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    from romatch import roma_outdoor
    roma = roma_outdoor(device="cuda")
    roma.upsample_preds = False
    roma.symmetric = False
    # Production warms the model up with roma_model.match(), whose first
    # statement is self.train(False).  Without it the model stays in train
    # mode, where RoMa's encoder applies its stochastic-depth regulariser and
    # the certainty map collapses onto the background (foreground hit rate
    # 13 % instead of 83 %).  Mirror the production state exactly.
    roma.eval()

    cams = build_cameras(args.transforms, args.images)
    wvts = torch.stack([c.world_view_transform.flatten() for c in cams], axis=0)
    closest = k_closest_vectors(wvts, 1).numpy()

    # EDGS convention: foreground is 0 in the mask handed to corr_init.
    edgs_masks = np.stack([(c.mask == 0).astype(np.uint8) for c in cams])
    fg_ratio = [float((c.mask > 0).mean()) for c in cams]

    sources = ([int(s) for s in args.sources.split(",") if s != ""]
               if not args.all else list(range(len(cams))))
    records = []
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
        upper_thresh = roma.sample_thresh
        certainty[certainty > upper_thresh] = 1
        certainty = certainty.reshape(-1)
        H, W = certainties_max.shape

        good_samples = torch.multinomial(
            certainty, num_samples=min(args.matches_per_ref, len(certainty)), replacement=False)
        matches = warps_max.reshape(-1, 4)[good_samples]

        # --- stage 2: foreground test in both views -------------------------
        with torch.no_grad():
            kptsA_all, kptsB_all, _, _, _ = extract_keypoints_and_colors(
                imA, imB_compound, certainties_max, certainties_max_idcs, matches,
                roma, source_idx=source_idx, neighbor_idx=nn_idx, mask=None)
            kptsA_fg, kptsB_fg, _, _, _ = extract_keypoints_and_colors(
                imA, imB_compound, certainties_max, certainties_max_idcs, matches,
                roma, source_idx=source_idx, neighbor_idx=nn_idx, mask=edgs_masks)

        # --- stage 3: triangulation reprojection error ----------------------
        with torch.no_grad():
            n = len(kptsA_fg)
            if n:
                pts, err1, err2 = triangulate_points(
                    P1=torch.stack([src.full_proj_transform] * n, axis=0),
                    P2=torch.stack([nb.full_proj_transform] * n, axis=0),
                    k1_x=kptsA_fg[:, 0], k1_y=kptsA_fg[:, 1],
                    k2_x=kptsB_fg[:, 0], k2_y=kptsB_fg[:, 1])
                err = np.maximum(err1, err2)
                n_proj_ok = int((err < args.proj_err_tolerance).sum())
                err_q = np.percentile(err, [50, 75, 90, 95, 99]).round(6).tolist()
            else:
                n_proj_ok, err_q = 0, []

        # --- diagnostics ----------------------------------------------------
        cert = certainty.detach().cpu().numpy().reshape(H, W)
        mask_src = (edgs_masks[source_idx] == 0)
        fg_mass = float(cert[mask_src].sum() / max(cert.sum(), 1e-9))
        sample_in_fg = float(mask_src.reshape(-1)[good_samples.detach().cpu().numpy()].mean())

        records.append(dict(
            source=source_idx, neighbour=nn_idx,
            fg_ratio_src=fg_ratio[source_idx], fg_ratio_nb=fg_ratio[nn_idx],
            certainty_fg_mass=fg_mass,
            sample_hit_rate_fg_B=sample_in_fg,
            n_sampled=int(len(good_samples)),
            n_mask_pass=n, n_proj_ok=n_proj_ok,
            proj_err_pct=err_q,
        ))
        print(json.dumps(records[-1]), flush=True)

    summary = dict(
        dataset=args.dataset, n_cameras=len(cams),
        matches_per_ref=args.matches_per_ref,
        proj_err_tolerance=args.proj_err_tolerance,
        mean_fg_ratio=float(np.mean(fg_ratio)),
        records=records,
    )
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
