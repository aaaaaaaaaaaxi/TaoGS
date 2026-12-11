"""A point budget that scales with the canvas of the prepared dataset.

The motion stage is budgeted in Gaussians, but what that budget has to buy is
pixels.  A fixed number of Gaussians covers the face of a 1920x1080 canvas
and smears it on a 2048x1500 one, because the latter shows 1.93x more subject
area.  The preparation therefore records the content box of the canvas it
wrote and the content box the same source would have on the reference
1920x1080 canvas, and the budget is scaled by the ratio of the two areas.

The reference canvas is the TaoGS default (1920x1080) and the base budget is
the 20000 points that used to be hardcoded for it, so a dataset prepared on
the reference canvas keeps exactly the old numbers and nobody has to remember
a parameter.
"""

import json
import os

# The canvas the base budget was measured on, and the budget itself.
REFERENCE_CANVAS = (1920, 1080)
BASE_TARGET_POINTS = 20000

# Sentinel for "scale this budget with the canvas of the prepared dataset".
# It is negative, so it can never collide with a real point count.
AUTO_TARGET_POINTS = -1


def content_box(source_size, canvas_size, preserve_aspect=True):
    """Return the (w, h) of the content box a source occupies on a canvas.

    Without --preserve-aspect the source is stretched onto the whole canvas,
    so the content box is the canvas.  With it, a single uniform scale is used
    and the leftover canvas is padded with white, so the content box is the
    largest centred box with the aspect ratio of the source.
    """
    source_w, source_h = int(source_size[0]), int(source_size[1])
    canvas_w, canvas_h = int(canvas_size[0]), int(canvas_size[1])
    if source_w < 1 or source_h < 1 or canvas_w < 1 or canvas_h < 1:
        raise ValueError(
            "Invalid source %s or canvas %s" % (source_size, canvas_size)
        )
    if not preserve_aspect:
        return canvas_w, canvas_h
    scale = min(canvas_w / source_w, canvas_h / source_h)
    return int(round(source_w * scale)), int(round(source_h * scale))


def scaled_target_points(base_points, content_size, reference_content_size):
    """Scale a point budget from the reference canvas to this canvas.

    The budget is matched to the subject area, not to the canvas area: a
    letterboxed 1920x1080 canvas shows 1475x1080 pixels of subject, while a
    2048x1500 canvas of the same source shows 2048x1500 of it.
    """
    base_points = int(base_points)
    content_area = int(content_size[0]) * int(content_size[1])
    reference_area = int(reference_content_size[0]) * int(reference_content_size[1])
    if base_points < 1:
        raise ValueError("The base point budget must be positive, got %d" % base_points)
    if content_area < 1 or reference_area < 1:
        raise ValueError(
            "Invalid content boxes %s and %s" % (content_size, reference_content_size)
        )
    return int(round(base_points * content_area / reference_area))


def resolve_point_budget(base_points, geometry):
    """Return the point budget of a dataset with the given canvas geometry.

    ``geometry`` is what read_canvas_geometry returns, or None for a dataset
    that carries no canvas geometry.  Without it the budget of the reference
    canvas is used, the same way a dataset prepared before the key existed is
    treated.

    train.py and the pipeline both resolve their budget through this
    function, so the number the pipeline writes into its log is the number
    the training runs with.
    """
    base_points = int(base_points)
    if base_points < 1:
        raise ValueError("The base point budget must be positive, got %d" % base_points)
    if not geometry:
        return base_points
    return scaled_target_points(base_points,
                                geometry["content_size"],
                                geometry["reference_content_size"])


def read_canvas_geometry(source_path):
    """Read the canvas geometry the preparation recorded in transforms.json.

    Returns None when the dataset does not carry the geometry, which is the
    case for every dataset that was prepared before this key existed and for
    a plain COLMAP scene.
    """
    if not source_path:
        return None
    transforms_path = os.path.join(str(source_path), "transforms.json")
    if not os.path.isfile(transforms_path):
        return None
    try:
        with open(transforms_path) as handle:
            contents = json.load(handle)
    except (OSError, ValueError):
        return None
    geometry = contents.get("canvas") if isinstance(contents, dict) else None
    if not isinstance(geometry, dict):
        return None
    try:
        content_size = [int(value) for value in geometry["content_size"]]
        reference_content_size = [int(value) for value in geometry["reference_content_size"]]
    except (KeyError, TypeError, ValueError):
        return None
    if len(content_size) != 2 or len(reference_content_size) != 2:
        return None
    result = {
        "content_size": content_size,
        "reference_content_size": reference_content_size,
    }
    for key in ("canvas_size", "reference_canvas_size", "content_offset"):
        if key in geometry:
            try:
                result[key] = [int(value) for value in geometry[key]]
            except (TypeError, ValueError):
                pass
    return result
