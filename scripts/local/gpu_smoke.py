#!/usr/bin/env python3
"""GPU smoke test for the TaoGS environment.

Verifies that the three compiled CUDA extensions actually execute on the GPU
and that the alpha-aware preprocessing path produces a usable visibility mask.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = "/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS"
STG = "/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/taogs_seq_870_999"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

failures = []


def check(name, fn):
    try:
        fn()
        print(f"  [PASS] {name}", flush=True)
    except Exception as exc:  # noqa: BLE001
        failures.append((name, repr(exc)))
        print(f"  [FAIL] {name}: {exc!r}", flush=True)


print("=== GPU ===", flush=True)
print("torch:", torch.__version__, "| torch.version.cuda:", torch.version.cuda, flush=True)
assert torch.cuda.is_available(), "CUDA unavailable"
dev = torch.device("cuda")
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print("device:", name, "| compute capability sm_%d%d" % cap, flush=True)


def t_simple_knn():
    from simple_knn._C import distCUDA2
    pts = (torch.rand(2000, 3, device=dev) * 2 - 1).float()
    d = distCUDA2(pts)
    assert d.shape == (2000,), d.shape
    assert torch.isfinite(d).all()
    print("        distCUDA2 mean=%.4f" % float(d.mean()), flush=True)


def t_fused_ssim():
    from fused_ssim import fused_ssim
    a = torch.rand(1, 3, 128, 128, device=dev, requires_grad=True)
    b = torch.rand(1, 3, 128, 128, device=dev)
    s = fused_ssim(a, b)
    s.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    print("        fused_ssim=%.4f" % float(s), flush=True)


def t_rasterizer():
    """End-to-end TaoGS render on a synthetic scene."""
    from gaussian_renderer import render_taming
    from scene.gaussian_model import GaussianModel
    from scene.cameras import Camera
    from utils.graphics_utils import BasicPointCloud

    torch.manual_seed(0)
    pc = BasicPointCloud(
        points=(np.random.rand(3000, 3) * 2 - 1).astype(np.float32),
        colors=np.random.rand(3000, 3).astype(np.float32),
        normals=np.zeros((3000, 3), dtype=np.float32),
    )
    gs = GaussianModel(3)
    gs.create_from_pcd(pc, spatial_lr_scale=1.0)
    cam = Camera(colmap_id=0, R=np.eye(3), T=np.zeros(3), FoVx=0.9, FoVy=0.6,
                 image=torch.zeros(3, 64, 64), gt_alpha_mask=None,
                 image_name="smoke", uid=0, data_device="cuda")
    pipe = type("P", (), dict(separate_sh=True, convert_SHs_python=False,
                              compute_cov3D_python=False, debug=False))()
    bg = torch.tensor([1.0, 1.0, 1.0], device=dev)
    out = render_taming(cam, gs, pipe, bg)
    img = out["render"]
    assert img.shape == (3, 64, 64), img.shape
    assert torch.isfinite(img).all()
    print("        render mean=%.4f nonzero=%.2f%%" % (float(img.mean()), float((img > 0).float().mean() * 100)), flush=True)


def t_cotracker():
    """Run the real CoTracker pair inference on the staged alpha data."""
    from types import SimpleNamespace
    from prepare_processed_sequence import _load_model  # noqa: F401
    from cotracker_infer import _load_model
    from aggregate_flow_masks import _mask_from_pair
    import cv2
    from utils.image_utils import composite_over_white, foreground_mask

    model = _load_model(SimpleNamespace(
        cotracker_root=Path(REPO) / "third_party/co-tracker",
        checkpoint=Path(REPO) / "third_party/co-tracker/checkpoints/scaled_offline.pth",
        offline=True, use_v2_model=False), torch.device("cuda"))

    def load(frame):
        raw = cv2.imread(str(Path(STG) / str(frame) / "00.png"), cv2.IMREAD_UNCHANGED)
        assert raw is not None
        alpha = raw[:, :, 3]
        bgr = composite_over_white(raw[:, :, :3], alpha)
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
        alpha = cv2.resize(alpha, (1920, 1080), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb, foreground_mask(rgb, alpha).astype(np.float32)

    cur, fg = load(0)
    prev, _ = load(1)
    assert fg.any(), "empty foreground mask"
    pair = torch.from_numpy(np.stack([cur, prev])).permute(0, 3, 1, 2)[None].float().cuda()
    with torch.inference_mode():
        tracks, visible = model(pair, grid_size=81, grid_query_frame=0,
                                backward_tracking=False,
                                segm_mask=torch.from_numpy(fg)[None, None].cuda())
    mask = _mask_from_pair(tracks.cpu().numpy(), visible.cpu().numpy(),
                           mask_height=81, mask_width=144,
                           scale_x=1920 / 144, scale_y=1080 / 81)
    newly = (mask == 0)
    print("        前景占比=%.2f%%  轨迹点=%d  新可见格子=%d/%d (%.2f%%)" % (
        fg.mean() * 100, tracks.shape[-2], int(newly.sum()), mask.size,
        newly.mean() * 100), flush=True)
    assert newly.any(), "no newly-visible cells detected"


print("=== 扩展 ===", flush=True)
check("simple_knn distCUDA2", t_simple_knn)
check("fused_ssim", t_fused_ssim)
check("diff_gaussian_rasterization (TaoGS render)", t_rasterizer)
print("=== CoTracker3 (可见性预处理) ===", flush=True)
check("CoTracker3 真实帧对推理", t_cotracker)

print("\n=== 汇总 ===", flush=True)
if failures:
    for n, e in failures:
        print("  FAILED:", n, e, flush=True)
    sys.exit(1)
print("  全部通过", flush=True)
