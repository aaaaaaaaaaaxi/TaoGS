#!/usr/bin/env python
"""Isolate why the probe under-counts EDGS candidates against production.

The production path (utils.corr_init.init_gaussians_with_corr) picks each
source view's neighbour with k_closest_vectors on the *CUDA* tensor of the
flattened world_view_transform, i.e. torch.cdist(..., p=2) on GPU.  The probe
ran the same selection on CPU.  torch.cdist uses a different algorithm per
device (matmul-based on CUDA), so near-duplicate cameras can be paired with
different neighbours -- and a different neighbour is a different image pair,
hence a completely different correspondence yield.

This script, in one process:
  1. runs the production path and records its total,
  2. recomputes the pairing on CUDA and on CPU and diffs them,
  3. re-runs the probe's per-pair instrumentation with BOTH pairings.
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


def instrumented_sweep(cams, edgs_mask, roma, closest, tolerance, matches_per_ref):
    """The probe's per-pair instrumentation, driven by a given pairing."""
    per_pair = {}
    for source_idx in range(len(cams)):
        nn_idx = int(closest[source_idx, 0])
        src, nb = cams[source_idx], cams[nn_idx]
        cert_max, warps_max, cert_idcs, imA, imB_compound, cert_all, warps_all = \
            aggregate_confidences_and_warps(cams, closest, roma, source_idx,
                                            False, {})
        certainty = cert_max.clone()
        certainty[certainty > roma.sample_thresh] = 1
        certainty = certainty.reshape(-1)
        good = torch.multinomial(
            certainty, num_samples=min(matches_per_ref, len(certainty)), replacement=False)
        matches = warps_max.reshape(-1, 4)[good]
        with torch.no_grad():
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
        per_pair[source_idx] = dict(neighbour=nn_idx, n_mask_pass=n, n_proj_ok=ok)
    return per_pair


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
    edgs_mask = np.logical_not(masks != 0).astype(np.uint8)

    class Cfg:
        matches_per_ref = 16000
        num_refs = 180
        nns_per_ref = 1
        scaling_factor = 0.001
        proj_err_tolerance = 0.002
        roma_model = "outdoors"

    gauss = FakeGaussian("cuda")
    data = CI.init_gaussians_with_corr(gauss, cams, Cfg(), "cuda",
                                       roma_model=roma, mask=edgs_mask,
                                       return_new_data=True)
    real_total = int(data["new_xyz"].shape[0])
    print("PRODUCTION-PATH TOTAL:", real_total, flush=True)

    # --- pairing: CUDA (as production) vs CPU (as the probe) ---------------
    wvts_cuda = torch.stack([c.world_view_transform.flatten() for c in cams], axis=0)
    wvts_cpu = wvts_cuda.cpu()
    pair_cuda = k_closest_vectors(wvts_cuda, 1).cpu().numpy()
    pair_cpu = k_closest_vectors(wvts_cpu, 1).numpy()
    diff = [int(i) for i in range(len(cams)) if pair_cuda[i, 0] != pair_cpu[i, 0]]
    print("PAIRING DIFFERS FOR %d/%d sources" % (len(diff), len(cams)), flush=True)
    print("  differing sources:", diff[:40], flush=True)
    for i in diff[:12]:
        print("    src %d: cuda->%d  cpu->%d" % (i, pair_cuda[i, 0], pair_cpu[i, 0]), flush=True)

    # --- per-pair instrumentation with each pairing ------------------------
    pp_cuda = instrumented_sweep(cams, edgs_mask, roma, pair_cuda, 0.002, 16000)
    tot_cuda = sum(v["n_proj_ok"] for v in pp_cuda.values())
    print("INSTRUMENTED with CUDA pairing: total =", tot_cuda, flush=True)

    pp_cpu = instrumented_sweep(cams, edgs_mask, roma, pair_cpu, 0.002, 16000)
    tot_cpu = sum(v["n_proj_ok"] for v in pp_cpu.values())
    print("INSTRUMENTED with CPU pairing:  total =", tot_cpu, flush=True)

    json.dump({"production_total": real_total,
               "instrumented_cuda_total": tot_cuda,
               "instrumented_cpu_total": tot_cpu,
               "pairing_diff_sources": diff,
               "pair_cuda": pair_cuda[:, 0].tolist(),
               "pair_cpu": pair_cpu[:, 0].tolist(),
               "per_pair_cuda": pp_cuda,
               "per_pair_cpu": pp_cpu},
              open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
