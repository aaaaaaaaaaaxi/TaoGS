#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import numpy as np
import torch

# TaoGS treats a pixel as background when every colour channel reaches this
# level, and as foreground otherwise.
BACKGROUND_LEVEL = 250


def split_alpha(image):
    """Split a uint8 HxWx3 or HxWx4 array into ``(rgb, alpha)``.

    ``alpha`` is None when the input carries no alpha channel.
    """
    if image.ndim == 3 and image.shape[2] == 4:
        return np.ascontiguousarray(image[..., :3]), np.ascontiguousarray(image[..., 3])
    return image, None


def composite_over_white(rgb, alpha):
    """Alpha-composite straight-alpha RGB over an opaque white background."""
    weight = alpha.astype(np.float32) / 255.0
    blended = rgb.astype(np.float32) * weight[..., None] + 255.0 * (1.0 - weight[..., None])
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def foreground_mask(rgb, alpha=None):
    """Foreground mask in the TaoGS convention: 255 foreground, 0 background.

    An alpha channel defines the foreground exactly.  Without alpha the
    white-background heuristic is used, which only works when the background
    really is white.
    """
    if alpha is not None:
        return (alpha > 0).astype(np.uint8) * 255
    return np.any(rgb < BACKGROUND_LEVEL, axis=-1).astype(np.uint8) * 255


def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

def psnr(img1, img2):
    mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))
