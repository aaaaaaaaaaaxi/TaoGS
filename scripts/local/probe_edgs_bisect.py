#!/usr/bin/env python
"""Bisect the EDGS probe's deficit: fake cameras vs real cameras, and the
probe's double extract_keypoints_and_colors call vs a single call.

Four modes on the same dataset:
  1. fake cameras + double call   (what scripts/local/probe_edgs_yield.py does)
  2. fake cameras + single call
  3. real cameras + double call
  4. real cameras + single call
plus the production path total as the reference.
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

import utils.corr_init as CI  # noqa: E402
from scene.dataset_readers import readCamerasFromTransforms  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from utils.general_utils import PILtoTorch  # noqa: E402
from utils.corr_init import (  # noqa: E402
    aggregate_confidences_and_warps,
    extract_keypoints_and_colors,
    k_closest_vectors,
    triangulate_points,
)

FLIP = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])


class FakeCamera:
    def __init__(self, w2c, image, mask, fx, fy, w, h):
        self.w2c = w2c
        self.original_image = image
        self.mask = mask
        self.image_width = w
        self.image_height = h
        self.FoVx = 2 * np.arctan(w / (2 * fx))
        self.FoVy = 2 * np.arctan(h / (2 * fy))
        from utils.graphics_utils import getProjectionMatrix
        proj = getProjectionMatrix(znear=0.01, zfar=100.0,
                                   fovX=self.FoVx, fovY=self.FoVy).numpy()
        self.full_proj_transform = torch.tensor((proj @ w2c).T, dtype=torch.float32)
        self.world_view_transform = torch.tensor(w2c.T, dtype=torch.float32)
        self.camera_center = torch.tensor(np.linalg.inv(w2c)[:3, 3], dtype=torch.float32)


class FakeGaussian:
    def __init__(self, device):
        self._features_rest = torch.zeros((0, 3), device=device)
        self._opacity = torch.zeros((0, 1), device=device)
        self._rotation = torch.zeros((0, 4), device=device)
        self.max_sh_degree = 3

    def scaling_inverse_activation(self, s):
        return torch.log(torch.sqrt(s + 1e-8))

    def densification_postfix(self, *a, **k):
        raise AssertionError("unexpected")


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


def fake_cameras(transforms_path, image_dir):
    frames = json.load(open(transforms_path))["frames"]
    from utils.graphics_utils import getWorld2View2
    from utils.image_utils import foreground_mask
    cams = []
    for frame in frames:
        matrix = np.linalg.inv(np.matmul(np.array(frame["transform_matrix"]), FLIP))
        w2c = getWorld2View2(matrix[:3, :3].T, matrix[:3, 3])
        pil = Image.open(os.path.join(image_dir, frame["file_path"]))
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        pil = pil.resize((int(frame["w"]), int(frame["h"])), Image.LANCZOS)
        arr = np.asarray(pil)
        mask = foreground_mask(arr)
        image = torch.tensor(arr.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        cams.append(FakeCamera(w2c, image, mask, frame["fl_x"], frame["fl_y"],
                                frame["w"], frame["h"]))
    return cams


def sweep(cams, edgs_mask, roma, closest, double_call, tolerance=0.002, mpr=16000):
    total = 0
    per_pair = {}
    for source_idx in range(len(cams)):
        nn_idx = int(closest[source_idx, 0])
        src, nb = cams[source_idx], cams[nn_idx]
        cert_max, warps_max, cert_idcs, imA, imB_compound, _, _ = \
            aggregate_confidences_and_warps(cams, closest, roma, source_idx, False, {})
        certainty = cert_max.clone()
        certainty[certainty > roma.sample_thresh] = 1
        certainty = certainty.reshape(-1)
        good = torch.multinomial(certainty, num_samples=min(mpr, len(certainty)),
                                 replacement=False)
        matches = warps_max.reshape(-1, 4)[good]
        with torch.no_grad():
            if double_call:
                extract_keypoints_and_colors(imA, imB_compound, cert_max, cert_idcs,
                                             matches, roma, source_idx=source_idx,
                                             neighbor_idx=nn_idx, mask=None)
            kA, kB, _, _, _ = extract_keypoints_and_colors(
                imA, imB_compound, cert_max, cert_idcs, matches, roma,
                source_idx=source_idx, neighbor_idx=nn_idx, mask=edgs_mask)
            n = len(kA)
            ok = 0
            if n:
                _, e1, e2 = triangulate_points(
                    P1=torch.stack([src.full_proj_transform] * n, axis=0),
                    P2=torch.stack([nb.full_proj_transform] * n, axis=0),
                    k1_x=kA[:, 0], k1_y=kA[:, 1], k2_x=kB[:, 0], k2_y=kB[:, 1])
                ok = int((np.maximum(e1, e2) < tolerance).sum())
        total += ok
        per_pair[source_idx] = ok
    return total, per_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from romatch import roma_outdoor
    roma = roma_outdoor(device="cuda")
    roma.upsample_preds = False
    roma.symmetric = False

    cams_r, masks = real_cameras(args.prepared)
    edgs_mask = np.logical_not(masks != 0).astype(np.uint8)
    cams_f = fake_cameras(args.transforms, os.path.join(args.prepared, "0"))

    # pairing exactly as production computes it (CUDA, flattened w2c)
    wvts = torch.stack([c.world_view_transform.flatten() for c in cams_r], axis=0)
    closest = k_closest_vectors(wvts, 1).cpu().numpy()

    class Cfg:
        matches_per_ref = 16000
        num_refs = 180
        nns_per_ref = 1
        scaling_factor = 0.001
        proj_err_tolerance = 0.002
        roma_model = "outdoors"

    prod = CI.init_gaussians_with_corr(FakeGaussian("cuda"), cams_r, Cfg(), "cuda",
                                        roma_model=roma, mask=edgs_mask,
                                        return_new_data=True)
    prod_total = int(prod["new_xyz"].shape[0])
    print("production path total :", prod_total, flush=True)

    out = {"production_total": prod_total}
    for tag, cams in (("fake", cams_f), ("real", cams_r)):
        for dbl in (True, False):
            t, per = sweep(cams, edgs_mask, roma, closest, dbl)
            key = "%s+%s" % (tag, "double" if dbl else "single")
            out[key] = t
            out[key + "_per_pair"] = per
            print("%-14s total : %d" % (key, t), flush=True)

    json.dump(out, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
