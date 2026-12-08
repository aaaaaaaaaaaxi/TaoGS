#!/usr/bin/env python3
"""Smoke test for the TaoGS rasterizer extension.

Checks two things on a real GPU:

1. the extension loads and runs a forward + backward pass, and
2. a channel whose colour is clamped to zero still receives a gradient.

The second check is the whole point of the straight-through change in
cuda_rasterizer/backward.cu: with the original code the gradient of a clamped
channel is multiplied by zero, so a point that starts on the clamp boundary
can never recover its colour.  With the straight-through estimator the
gradient passes through unchanged.

The test deliberately puts a Gaussian at a negative colour so that its green
channel is clamped in the forward pass, and then checks that the green
gradient is non-zero.

The call mirrors gaussian_renderer/__init__.py: the colour has to go through
the dc + shs path, because colors_precomp bypasses the clamp entirely in this
fork.
"""
import sys

import torch

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

dev = torch.device("cuda")
print("device:", torch.cuda.get_device_name(0), flush=True)

N = 4
SH_C0 = 0.28209479177387814

means = torch.tensor([[0.0, 0.0, 2.0],
                      [0.1, 0.0, 2.0],
                      [-0.1, 0.0, 2.0],
                      [0.0, 0.1, 2.0]], dtype=torch.float32, device=dev)
# f_dc such that the rendered colour is (0.8, -0.2, 0.8): the green channel
# is negative, so the forward pass clamps it to zero.
dc = torch.tensor([[[(0.8 - 0.5) / SH_C0, (-0.2 - 0.5) / SH_C0, (0.8 - 0.5) / SH_C0]]] * N,
                   dtype=torch.float32, device=dev).requires_grad_(True)
# The higher-order SH terms are unused at degree 0, but the storage has to
# exist for the kernel to take the SH path.
shs = torch.zeros((N, 15, 3), dtype=torch.float32, device=dev).requires_grad_(True)
# The rasterizer always allocates a gradient for the 2D screen-space points,
# so that input has to be a Variable as well -- otherwise autograd refuses
# the whole backward pass.
means2D = torch.zeros((N, 3), dtype=torch.float32, device=dev).requires_grad_(True)
opacity = torch.full((N, 1), 0.8, dtype=torch.float32, device=dev).requires_grad_(True)
scales = torch.full((N, 3), 0.05, dtype=torch.float32, device=dev).requires_grad_(True)
rotations = torch.zeros((N, 4), dtype=torch.float32, device=dev)
rotations[:, 0] = 1.0
rotations.requires_grad_(True)

viewpoint = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
raster_settings = GaussianRasterizationSettings(
    image_height=64, image_width=64,
    tanfovx=0.5, tanfovy=0.5,
    bg=torch.zeros(3, dtype=torch.float32, device=dev),
    scale_modifier=1.0, viewmatrix=torch.eye(4, dtype=torch.float32, device=dev),
    projmatrix=torch.eye(4, dtype=torch.float32, device=dev),
    sh_degree=0, campos=viewpoint, prefiltered=False, debug=False,
    pixel_weights=None)

rasterizer = GaussianRasterizer(raster_settings=raster_settings)
print("dc: requires_grad=%s shape=%s" % (dc.requires_grad, tuple(dc.shape)), flush=True)
print("shs: requires_grad=%s  means2D: requires_grad=%s" % (shs.requires_grad, means2D.requires_grad), flush=True)
out = rasterizer(
    means3D=means, means2D=means2D, dc=dc, shs=shs, colors_precomp=None,
    opacities=opacity, scales=scales, rotations=rotations, cov3D_precomp=None)

image = out[0]
# The CUDA writes out_color[ch * H * W + pix_id], i.e. the image comes back
# in channel-major (3, H, W) order.
print("image shape:", tuple(image.shape), flush=True)
green = image[1]
print("rendered green range: [%.4f, %.4f]  (must be >= 0, i.e. clamped)"
      % (float(green.min()), float(green.max())), flush=True)
assert float(green.min()) >= 0.0, "the forward pass must still clamp"

target = torch.tensor([0.9, 0.9, 0.9], device=dev).view(3, 1, 1)
loss = (image - target).abs().sum()
loss.backward()

g = dc.grad
print("dc gradient:", g.reshape(N, 3)[0].tolist(), flush=True)
grad_green = float(g[:, 0, 1].abs().max())
grad_red = float(g[:, 0, 0].abs().max())
print("|dL/d(green)| max = %.6e   (unclamped red = %.6e)" % (grad_green, grad_red), flush=True)

if grad_green <= 0.0:
    print("FAIL: the clamped green channel received no gradient; the "
          "straight-through change is not in the installed extension", flush=True)
    sys.exit(1)
if grad_green >= grad_red:
    print("FAIL: the clamped green gradient is not smaller than the unclamped "
          "red one; the forward pass is probably not clamping any more", flush=True)
    sys.exit(1)

print("PASS: the clamped channel still receives a gradient "
      "(straight-through estimator active)", flush=True)
