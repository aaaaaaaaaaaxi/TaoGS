#!/usr/bin/env python
"""Run the production EDGS path and the probe path side by side.

The probe (scripts/local/probe_edgs_yield.py) reproduces the candidate count
with a large deficit against the production run.  This script runs the *real*
code path -- the repository's own dataset reader plus utils.corr_init's
init_gaussians_with_corr -- and the probe's hand-built cameras through the same
function, and reports the per-source counts of both, so the difference can be
localised.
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

from scene.dataset_readers import readCamerasFromTransforms  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from utils.general_utils import PILtoTorch  # noqa: E402
from utils.graphics_utils import focal2fov  # noqa: E402
from utils.corr_init import init_gaussians_with_corr  # noqa: E402

FLIP = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])


class FakeGaussian:
    """Minimal stand-in for GaussianModel: only the fields corr_init reads."""

    def __init__(self, device):
        self._features_rest = torch.zeros((0, 3), device=device)
        self._opacity = torch.zeros((0, 1), device=device)
        self._rotation = torch.zeros((0, 4), device=device)
        self.max_sh_degree = 3
        self.device = device

    def scaling_inverse_activation(self, s):
        return torch.log(torch.sqrt(s + 1e-8))

    def densification_postfix(self, *a, **k):
        raise AssertionError("return_new_data=True must not reach the postfix")


def real_cameras(path):
    infos = readCamerasFromTransforms(path, "transforms.json", True, ".png",
                                      load_frame_id=0, no_image=False,
                                      sparse_view=False, stage=1)
    cams = []
    for ci in infos:
        img = PILtoTorch(ci.image, ci.image.size)
        cams.append(Camera(colmap_id=ci.uid, R=ci.R, T=ci.T,
                           FoVx=ci.FovX, FoVy=ci.FovY, image=img[:3, ...],
                           gt_alpha_mask=None, image_name=ci.image_name,
                           uid=ci.uid, data_device="cuda"))
    masks = np.stack([np.asarray(c.mask) for c in infos])
    return cams, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from romatch import roma_outdoor
    roma = roma_outdoor(device="cuda")
    roma.upsample_preds = False
    roma.symmetric = False

    cams, masks = real_cameras(args.prepared)
    print("real cameras:", len(cams), "mask shape", masks.shape, flush=True)

    edgs_mask = np.logical_not(masks != 0).astype(np.uint8)

    class Cfg:
        matches_per_ref = 16000
        num_refs = 180
        nns_per_ref = 1
        scaling_factor = 0.001
        proj_err_tolerance = 0.002
        roma_model = "outdoors"

    gauss = FakeGaussian("cuda")
    data = init_gaussians_with_corr(gauss, cams, Cfg(), "cuda",
                                    roma_model=roma, mask=edgs_mask,
                                    return_new_data=True)
    n = int(data["new_xyz"].shape[0])
    print("PRODUCTION-PATH TOTAL:", n, flush=True)

    # Per-source attribution by colour, exactly as the offline analysis does.
    from utils.sh_utils import RGB2SH
    colors = data["new_features_dc"][:, 0].detach().cpu().numpy()
    rgb = (colors * 0.28209479177387814 + 0.5).clip(0, 1)
    xyz = data["new_xyz"].detach().cpu().numpy()
    best = np.full(len(xyz), 1e9)
    owner = np.full(len(xyz), -1, dtype=int)
    imgs = []
    for ci in readCamerasFromTransforms(args.prepared, "transforms.json", True,
                                        ".png", load_frame_id=0, no_image=False,
                                        sparse_view=False, stage=1):
        imgs.append(np.asarray(ci.image).astype(np.float32) / 255.0)
    for i, cam in enumerate(cams):
        M = np.linalg.inv(cam.world_view_transform.transpose(0, 1).cpu().numpy())
        X = xyz @ M[:3, :3].T + M[:3, 3]
        z = X[:, 2]
        fx = imgs[i].shape[1] / (2 * np.tan(cam.FoVx / 2))
        fy = imgs[i].shape[0] / (2 * np.tan(cam.FoVy / 2))
        u = fx * X[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + imgs[i].shape[1] / 2
        v = fy * X[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z) + imgs[i].shape[0] / 2
        H, W = imgs[i].shape[:2]
        ok = (z > 1e-6) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        ui = np.clip(u.astype(int), 0, W - 1)
        vi = np.clip(v.astype(int), 0, H - 1)
        err = np.abs(imgs[i][vi, ui] - rgb).sum(1)
        err[~ok] = 1e9
        m = err < best
        best[m] = err[m]
        owner[m] = i
    cnt = np.bincount(owner, minlength=len(cams))
    print("PER-SOURCE COUNTS:", json.dumps(cnt.tolist()), flush=True)
    json.dump({"total": n, "per_source": cnt.tolist()},
              open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
