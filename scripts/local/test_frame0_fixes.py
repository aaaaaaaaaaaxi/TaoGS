#!/usr/bin/env python3
"""CPU checks for the frame-0 reconstruction fixes.

These exercise the bookkeeping that is easy to get wrong: the anchor
reference has to follow the Gaussians through densification (which appends)
and pruning (which removes), and the scale clamp has to preserve the
anisotropy of a Gaussian while capping its largest axis.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scene.gaussian_model import GaussianModel
from utils.graph_utils import dynamicGS_term


class Stub:
    """The parts of GaussianModel the anchor bookkeeping touches."""

    def __init__(self, xyz):
        self._xyz = xyz
        self._xyz_static = None
        self.anchor_reference = None
        self._features_dc_static = None

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    _append_anchor_reference = GaussianModel._append_anchor_reference
    _mask_anchor_reference = GaussianModel._mask_anchor_reference
    set_anchor_reference = GaussianModel.set_anchor_reference
    clamp_scale = GaussianModel.clamp_scale
    clamp_features_dc_floor = GaussianModel.clamp_features_dc_floor


def test_anchor_follows_densify_and_prune():
    xyz = torch.randn(5, 3)
    stub = Stub(xyz)
    stub._scaling = torch.log(torch.full((5, 3), 0.002))
    stub.set_anchor_reference()
    assert stub.anchor_reference.shape == (5, 3)
    assert torch.allclose(stub.anchor_reference, xyz)

    # densification appends two new Gaussians
    new_xyz = torch.randn(2, 3)
    stub._xyz = torch.cat((stub._xyz, new_xyz), dim=0)
    stub._append_anchor_reference(new_xyz)
    assert stub.anchor_reference.shape == (7, 3)
    assert torch.allclose(stub.anchor_reference[5:], new_xyz)

    # pruning keeps indices 0, 2, 3, 4, 5, 6
    keep = torch.tensor([True, False, True, True, True, True, True])
    stub._xyz = stub._xyz[keep]
    stub._mask_anchor_reference(keep)
    assert stub.anchor_reference.shape == (6, 3)
    assert torch.allclose(stub.anchor_reference[1:], stub._xyz[1:])

    # the loss must be computable and must vanish at the reference
    loss = dynamicGS_term.first_frame_anchor_loss(stub)
    assert loss is not None and abs(float(loss)) < 1e-12
    stub._xyz = stub._xyz + 0.25
    loss = dynamicGS_term.first_frame_anchor_loss(stub)
    # 6 points survive at this point, each displaced by 0.25 on all three
    # axes -> ||d||^2 = 3*0.25^2 per point, summed over the points.
    assert abs(float(loss) - 6 * 3 * 0.25 ** 2) < 1e-9, float(loss)
    print("  anchor reference follows densify/prune: OK")


def test_anchor_loss_scales_with_the_point_count():
    """The anchor must not be divided by the number of points.

    A mean over the points divides the gradient of every single point by N
    (20000 in the real run), which makes the anchor far too weak to hold
    anything in place -- the frame-0 cloud drifted a full metre while the
    anchor loss still read 1e-4.
    """
    def loss_for(n):
        stub = Stub(torch.randn(n, 3))
        stub._scaling = torch.log(torch.full((n, 3), 0.002))
        stub.set_anchor_reference()
        stub._xyz = stub._xyz + 0.01
        return float(dynamicGS_term.first_frame_anchor_loss(stub))

    small = loss_for(3)
    large = loss_for(30)
    assert abs(large / small - 10.0) < 1e-4, (small, large)
    print("  anchor loss scales with the point count (not a mean): OK")


def test_anchor_mismatch_is_skipped():
    xyz = torch.randn(4, 3)
    stub = Stub(xyz)
    stub._scaling = torch.log(torch.full((4, 3), 0.002))
    stub.set_anchor_reference()
    stub._xyz = torch.randn(6, 3)          # count changed behind our back
    assert dynamicGS_term.first_frame_anchor_loss(stub) is None
    print("  mismatched reference is skipped instead of crashing: OK")


def test_clamp_scale_preserves_anisotropy():
    scaling = torch.tensor([[0.02, 0.001, 0.0005],
                            [0.0004, 0.0004, 0.0004]])
    stub = Stub(torch.zeros(2, 3))
    stub._scaling = torch.log(scaling)
    stub._scaling_static = None
    clamped = stub.clamp_scale(0.005)
    assert clamped == 1, clamped
    out = torch.exp(stub._scaling)
    assert abs(float(out[0, 0]) - 0.005) < 1e-9
    ratio_before = scaling[0, 0] / scaling[0, 2]
    ratio_after = out[0, 0] / out[0, 2]
    assert abs(float(ratio_before - ratio_after)) < 1e-4
    assert torch.allclose(out[1], scaling[1])
    print("  clamp_scale caps the largest axis and keeps the anisotropy: OK")


def test_scaling_control_loss_cap():
    class M:
        def __init__(self, scaling):
            self._scaling = torch.log(scaling)

        @property
        def get_scaling(self):
            return torch.exp(self._scaling)

    scaling = torch.full((4, 3), 0.002)
    m = M(scaling)
    # without a cap the relative bound is far below the scales
    plain = float(dynamicGS_term.scaling_control_loss(m, threshold_coefficient=6.0))
    assert plain == 0.0, plain
    scaling = torch.full((4, 3), 0.02)
    m = M(scaling)
    capped = float(dynamicGS_term.scaling_control_loss(m, threshold_coefficient=6.0,
                                                       absolute_cap=0.005))
    assert capped > 0.0, capped
    print("  scaling_control_loss honours the absolute cap: OK")


def test_color_floor_lifts_points_off_the_clamp():
    """The seed colours must not start on the rasteriser's zero clamp."""
    from utils.sh_utils import C0 as SH_C0

    boundary = -0.5 / SH_C0                      # RGB == 0 exactly
    # 3 Gaussians: one exactly on the boundary, one below it, one safely above
    dc = torch.tensor([[[boundary, 0.5, 0.0]],
                       [[boundary - 0.1, -0.5, 1.0]],
                       [[0.0, 1.0, 2.0]]], dtype=torch.float32)
    param = torch.nn.Parameter(dc.clone())
    stub = Stub(torch.zeros(3, 3))
    stub._features_dc = param

    lifted = stub.clamp_features_dc_floor(0.05)
    assert lifted == 2, lifted

    out = stub._features_dc.data
    lower = (0.05 - 0.5) / SH_C0
    assert torch.all(out >= lower - 1e-6), out
    # the lifted channels are exactly on the floor
    assert abs(float(out[0, 0, 0]) - lower) < 1e-6
    # the third Gaussian is untouched (its channels were already above the floor)
    assert torch.allclose(out[2], dc[2])
    # the upper bound is never touched: the rasteriser does not clamp there
    assert float(out[2, 0, 2]) == float(dc[2, 0, 2])
    # the parameter tensor itself must not be replaced (Adam keeps its state)
    assert stub._features_dc is param
    assert stub._features_dc.data_ptr() == param.data_ptr()

    # a non-positive margin is a no-op
    before = stub._features_dc.data.clone()
    assert stub.clamp_features_dc_floor(0.0) == 0
    assert torch.allclose(stub._features_dc.data, before)
    print("  clamp_features_dc_floor lifts seeds off the clamp in place: OK")


def test_color_floor_keeps_rendered_green_positive():
    """After the lift, every channel renders strictly above zero."""
    from utils.sh_utils import C0 as SH_C0

    dc = torch.tensor([[[-3.0, -3.0, -3.0]]], dtype=torch.float32)
    stub = Stub(torch.zeros(1, 3))
    stub._features_dc = torch.nn.Parameter(dc.clone())
    stub.clamp_features_dc_floor(0.05)
    rendered = 0.5 + SH_C0 * stub._features_dc.data
    assert float(rendered.min()) >= 0.05 - 1e-6, rendered
    print("  lifted channels render above zero, so the gradient survives: OK")


def test_reset_opacity_lowers_every_point():
    """reset_opacity must lower every opacity and keep the optimizer usable."""
    class O:
        def __init__(self, opacity):
            p = opacity.clamp(1e-6, 1 - 1e-6)
            self._opacity = torch.nn.Parameter(torch.log(p / (1.0 - p)))
            self._opacity_static = None
            self.optimizer = torch.optim.Adam(
                [{'params': [self._opacity], 'lr': 0.025, 'name': 'opacity'}],
                lr=0.0, eps=1e-15)

        @property
        def get_opacity(self):
            return torch.sigmoid(self._opacity)

        replace_tensor_to_optimizer = GaussianModel.replace_tensor_to_optimizer
        reset_opacity = GaussianModel.reset_opacity

    o = O(torch.tensor([1.0, 0.5, 0.02]))
    # give Adam some state so the replacement path is exercised
    o._opacity.grad = torch.zeros_like(o._opacity)
    o.optimizer.step()

    assert o.reset_opacity() is True
    op = torch.sigmoid(o._opacity)
    assert torch.all(op <= 0.01 + 1e-6), op
    # the new parameter is registered with the optimizer and has its own state
    param = o.optimizer.param_groups[0]['params'][0]
    assert param is o._opacity
    assert o.optimizer.state[param]['exp_avg'].shape == o._opacity.shape
    print("  reset_opacity lowers every opacity and keeps the optimizer state: OK")


def test_new_switches_are_off_by_default():
    """The two new switches must not change the released behaviour."""
    import re

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "train.py")) as fh:
        src = fh.read()

    m = re.search(
        r'"--first_frame_color_margin",\s*\n\s*type=float,\s*\n\s*default=([0-9.]+)', src)
    assert m, "first_frame_color_margin default not found"
    assert float(m.group(1)) == 0.0, m.group(1)

    m = re.search(r'"--enable_opacity_reset",(.*?)\n    \)', src, re.S)
    assert m, "enable_opacity_reset not found"
    block = m.group(1)
    assert 'action="store_true"' in block, block
    assert "default=True" not in block, block
    if "default=" in block:
        assert "default=False" in block, block

    # and both call sites must be guarded by the switch
    assert src.count("args.enable_opacity_reset") == 2, src.count("args.enable_opacity_reset")
    assert src.count("args.first_frame_color_margin") == 3, src.count("args.first_frame_color_margin")
    print("  the two new switches default to off and are guarded: OK")


def test_split_children_inherit_the_parent_anchor():
    """A split child must inherit the anchor reference of its parent.

    The densifier samples the child around the parent, so the child's birth
    position is not the parent's position.  If the child took its birth
    position as its anchor reference, the reference would follow the cloud
    away and the anchor would stop holding anything.
    """
    class M(Stub):
        def __init__(self, xyz):
            n = xyz.shape[0]
            self._xyz = torch.nn.Parameter(xyz.clone().cuda())
            self._xyz_static = None
            self.anchor_reference = None
            self._features_dc = torch.nn.Parameter(torch.zeros(n, 1, 3, device="cuda"))
            self._features_rest = torch.nn.Parameter(torch.zeros(n, 15, 3, device="cuda"))
            self._opacity = torch.nn.Parameter(torch.zeros(n, 1, device="cuda"))
            # a large scale so that the sampled children land clearly away
            # from the parent
            self._scaling = torch.nn.Parameter(
                torch.log(torch.full((n, 3), 0.05, device="cuda")))
            self._rotation = torch.nn.Parameter(torch.zeros(n, 4, device="cuda"))
            self._rotation.data[:, 0] = 1.0
            self.percent_dense = 0.01
            self.track_aval_indices = True
            self._aval_indices = torch.arange(n, device="cuda")
            self.xyz_gradient_accum = torch.zeros((n, 1), device="cuda")
            self.denom = torch.zeros((n, 1), device="cuda")
            self.max_radii2D = torch.zeros((n,), device="cuda")
            self.optimizer = torch.optim.Adam([
                {'params': [self._xyz], 'lr': 1e-4, 'name': 'xyz'},
                {'params': [self._features_dc], 'lr': 1e-3, 'name': 'f_dc'},
                {'params': [self._features_rest], 'lr': 1e-4, 'name': 'f_rest'},
                {'params': [self._opacity], 'lr': 1e-2, 'name': 'opacity'},
                {'params': [self._scaling], 'lr': 1e-3, 'name': 'scaling'},
                {'params': [self._rotation], 'lr': 1e-3, 'name': 'rotation'},
            ], lr=0.0, eps=1e-15)

        densification_postfix = GaussianModel.densification_postfix
        cat_tensors_to_optimizer = GaussianModel.cat_tensors_to_optimizer
        densify_and_split = GaussianModel.densify_and_split
        prune_points = GaussianModel.prune_points
        _prune_optimizer = GaussianModel._prune_optimizer
        _append_anchor_reference = GaussianModel._append_anchor_reference
        _mask_anchor_reference = GaussianModel._mask_anchor_reference
        set_anchor_reference = GaussianModel.set_anchor_reference
        scaling_inverse_activation = torch.log
        opacity_activation = torch.sigmoid

    torch.manual_seed(0)
    if not torch.cuda.is_available():
        print("  split children inherit the parent's anchor reference: SKIPPED "
              "(needs a GPU; run with srun --overlap)")
        return
    xyz = torch.randn(4, 3)
    m = M(xyz)
    m.set_anchor_reference()
    reference = m.anchor_reference.clone()

    grads = torch.full((4, 1), 1e6, device="cuda")
    # the split criterion is scale > percent_dense * scene_extent
    m.densify_and_split(grads, 0.0, 1.0)

    # the parents are pruned, two children each survive
    assert m._xyz.shape[0] == 8, m._xyz.shape
    assert m.anchor_reference.shape[0] == 8
    # the children really moved away from the parent
    assert not torch.allclose(m._xyz.detach(), m.anchor_reference)
    # ... but their anchor reference is still the parent's position
    assert torch.allclose(m.anchor_reference, reference.repeat(2, 1)), \
        m.anchor_reference - reference.repeat(2, 1)
    print("  split children inherit the parent's anchor reference: OK")


def test_dc_floor_projection_keeps_the_colour_alive():
    """A channel that falls onto the clamp has to get its gradient back.

    The rasteriser turns ``f_dc`` into RGB and clamps negative results to zero;
    the backward pass then hands a zero gradient to a clamped channel.  The
    projection does not undo that step, but it lifts the channel above the
    clamp again, so the *next* forward pass sees a positive value and the
    gradient flows once more.
    """
    from utils.sh_utils import C0 as SH_C0

    boundary = -0.5 / SH_C0                       # RGB == 0 exactly
    floor = (0.01 - 0.5) / SH_C0                 # margin 0.01 in RGB units

    def rendered_green(f_dc_green):
        # forward: result = SH_C0 * f_dc + 0.5, clamped at zero
        return max(0.0, float(0.5 + SH_C0 * f_dc_green))

    def green_gradient(f_dc_green):
        # backward: a clamped channel is handed a zero gradient
        return 0.0 if rendered_green(f_dc_green) <= 0.0 else 1.0

    stub = Stub(torch.zeros(1, 3))
    stub._features_dc = torch.nn.Parameter(
        torch.tensor([[[0.0, boundary - 0.05, 0.0]]], dtype=torch.float32))

    # the optimiser step pushed the green channel below the clamp: it is dead
    green = float(stub._features_dc.data[0, 0, 1])
    assert rendered_green(green) == 0.0
    assert green_gradient(green) == 0.0

    # without the projection the channel stays dead for ever
    assert green_gradient(green) == 0.0

    # with the projection it is back above the clamp ...
    lifted = stub.clamp_features_dc_floor(0.01)
    assert lifted == 1, lifted
    green = float(stub._features_dc.data[0, 0, 1])
    assert abs(green - floor) < 1e-6, green
    assert rendered_green(green) >= 0.01 - 1e-6
    # ... and the next forward pass has a gradient again
    assert green_gradient(green) == 1.0

    # the projection is idempotent: a second pass changes nothing
    assert stub.clamp_features_dc_floor(0.01) == 0
    print("  the DC floor projection brings a clamped channel back to life: OK")


def test_dc_floor_projection_switch_is_off_by_default():
    """The new switch must not change the released behaviour."""
    import re

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "train.py")) as fh:
        src = fh.read()

    m = re.search(
        r'"--dc_floor_projection",\s*\n\s*type=float,\s*\n\s*default=([0-9.]+)', src)
    assert m, "dc_floor_projection default not found"
    assert float(m.group(1)) == 0.0, m.group(1)

    # both stages must be guarded, and the projection must run after the step
    motion_src = src[:src.index("def training_appearance")]
    appearance_src = src[src.index("def training_appearance"):]
    for label, part in (("motion", motion_src), ("appearance", appearance_src)):
        assert "if args.dc_floor_projection > 0:" in part, label
        step = part.index("optimizer.step()")
        proj = part.index("clamp_features_dc_floor(", step)
        assert proj > step, label
    print("  the DC floor projection switch is off by default and guarded: OK")


def test_gray_init_color_leaves_the_clamp():
    """Starting from a neutral grey must keep every seed off the clamp.

    A saturated garment has a green channel of exactly zero, which is exactly
    the value the rasteriser clamps.  A seed that starts there sits on the
    boundary and its colour can never be recovered.  DualGS sidesteps this by
    starting from the grey colours of the shared points3d.ply.
    """
    import numpy as np
    from utils.corr_init import dc_from_init_color
    from utils.sh_utils import C0 as SH_C0

    sampled = np.array([[163, 0, 21],        # saturated red garment
                         [243, 241, 221],    # white cloth
                         [10, 10, 10]], dtype=np.uint8)

    # the released behaviour: the colour of the source pixel
    dc = dc_from_init_color(sampled)
    rgb = dc[:, 0, :] * SH_C0 + 0.5
    assert abs(float(rgb[0, 1])) < 1e-6, rgb[0]     # the red garment is on the boundary
    assert abs(float(rgb[1, 1]) - 241.0 / 255.0) < 1e-4, rgb[1]

    # the override: one constant colour for every seed
    dc = dc_from_init_color(sampled, init_color_rgb=(127, 127, 127))
    assert dc.shape == (3, 1, 3), dc.shape
    assert torch.allclose(dc[0, 0], dc[1, 0]) and torch.allclose(dc[1, 0], dc[2, 0])
    rgb = dc[:, 0, :] * SH_C0 + 0.5
    # 127/255 in every channel, i.e. far away from the zero clamp
    assert torch.allclose(rgb, torch.full_like(rgb, 127.0 / 255.0), atol=1e-5), rgb
    assert float(rgb[:, 1].min()) > 0.49, rgb
    print("  the grey initialisation keeps every seed off the clamp: OK")


def test_init_color_gray_switch_is_off_by_default():
    """The new switch must not change the released behaviour."""
    import re

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "train.py")) as fh:
        src = fh.read()

    m = re.search(r'"--init_color_gray",(.*?)\n    \)', src, re.S)
    assert m, "init_color_gray not found"
    block = m.group(1)
    assert 'action="store_true"' in block, block
    assert "default=True" not in block, block

    # and the call site must only pass the colour when the switch is on
    m = re.search(r"init_color_rgb=\((.*?)\)\s*if args\.init_color_gray else None", src)
    assert m, "the call site does not guard the colour override"
    assert "127" in m.group(1), m.group(1)
    print("  the grey initialisation switch is off by default and guarded: OK")


def test_edge_child_colour_avoids_the_magenta_blend():
    """A child of a red parent and a blue neighbour must not be magenta.

    The edge densification interpolates the child's colour along the edge.
    Between a saturated red garment (green pinned at the clamp) and the blue
    embroidery that blend is a magenta, and the child is born opaque and
    large enough to paint the white cloth purple.
    """
    import torch
    from scene.gaussian_model import edge_child_features_dc
    from utils.sh_utils import RGB2SH, C0 as SH_C0

    # red garment (green pinned at the projection floor) and blue embroidery
    red_rgb = torch.tensor([[0.639, 0.010, 0.082]])
    blue_rgb = torch.tensor([[0.157, 0.353, 0.784]])
    red = RGB2SH(red_rgb).unsqueeze(1)
    blue = RGB2SH(blue_rgb).unsqueeze(1)
    w = torch.full((1, 2, 1), 0.5)

    interp, interp_ref = edge_child_features_dc(red, blue, w, child_color_from_parent=False)
    assert torch.allclose(interp, interp_ref)
    rgb = interp[:, 0, :] * SH_C0 + 0.5
    # the interpolated children are magenta: green below red and blue
    assert bool((rgb[:, 1] < rgb[:, 0]).all()), rgb
    assert bool((rgb[:, 1] < rgb[:, 2]).all()), rgb

    inherited, interp_ref2 = edge_child_features_dc(red, blue, w, child_color_from_parent=True)
    assert torch.allclose(interp_ref, interp_ref2)               # the diagnostic is unchanged
    assert not torch.allclose(inherited, interp_ref), "inherited children must not be the blend"
    assert torch.allclose(inherited, red.expand(-1, inherited.shape[0], -1)), inherited
    rgb2 = inherited[:, 0, :] * SH_C0 + 0.5
    assert torch.allclose(rgb2, red_rgb.expand_as(rgb2), atol=1e-5), rgb2
    print("  the edge children can inherit the parent's colour instead of blending to magenta: OK")


def test_densify_child_color_parent_switch_is_off_by_default():
    """The new switch must not change the released behaviour."""
    import re

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "train.py")) as fh:
        src = fh.read()

    m = re.search(r'"--densify_child_color_parent",(.*?)\n    \)', src, re.S)
    assert m, "densify_child_color_parent not found"
    block = m.group(1)
    assert 'action="store_true"' in block, block
    assert "default=True" not in block, block

    # and both densify call sites must pass it
    assert src.count("child_color_from_parent=args.densify_child_color_parent") == 2, \
        src.count("child_color_from_parent=args.densify_child_color_parent")
    print("  the child colour switch is off by default and wired to both call sites: OK")


if __name__ == "__main__":
    print("frame-0 fix unit checks")
    test_anchor_follows_densify_and_prune()
    test_anchor_mismatch_is_skipped()
    test_anchor_loss_scales_with_the_point_count()
    test_split_children_inherit_the_parent_anchor()
    test_clamp_scale_preserves_anisotropy()
    test_scaling_control_loss_cap()
    test_color_floor_lifts_points_off_the_clamp()
    test_color_floor_keeps_rendered_green_positive()
    test_reset_opacity_lowers_every_point()
    test_new_switches_are_off_by_default()
    test_dc_floor_projection_keeps_the_colour_alive()
    test_dc_floor_projection_switch_is_off_by_default()
    test_gray_init_color_leaves_the_clamp()
    test_init_color_gray_switch_is_off_by_default()
    test_edge_child_colour_avoids_the_magenta_blend()
    test_densify_child_color_parent_switch_is_off_by_default()
    print("all checks passed")
