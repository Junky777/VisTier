"""Spatial labels in the same padded coordinate system as the image encoders."""

import numpy as np

from ..geometry import LANDMARK_CHANNELS as LEAVES
from ..geometry import PARENT_CHANNELS as PARENTS

VIEW_SLOTS = ((0, 1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14))
FETAL_SLOTS = (0, 4, 7, 10, 13)


def _coordinates(image_hw, crop, oversample, valid_box=None):
    height, width = map(int, image_hw)
    x1, y1, x2, y2 = map(int, crop)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Crop must be a nonempty native-image rectangle")
    cw, ch = x2 - x1, y2 - y1
    scale = 224 / max(ch, cw)
    nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
    ox, oy = (224 - nw) // 2, (224 - nh) // 2
    if valid_box is not None:
        ox, oy, nw, nh = map(int, valid_box)
        if min(ox, oy) < 0 or min(nw, nh) < 1 or ox + nw > 224 or oy + nh > 224:
            raise ValueError("Invalid content rectangle on the 224-pixel canvas")
    px = (np.arange(224 * oversample, dtype=np.float32) + 0.5) / oversample
    xx, yy = px[None, :], px[:, None]
    content = (xx >= ox) & (xx < ox + nw) & (yy >= oy) & (yy < oy + nh)
    return (xx, yy, content), (ox - x1 * nw / cw, oy - y1 * nh / ch, width * nw / cw, height * nh / ch)


def _raster(shape, coords, geometry, stage):
    xx, yy, content = coords
    ox, oy, sx, sy = geometry
    x, y, w, h = np.asarray(shape["box"], dtype=np.float64)
    cx, cy = ox + (x + w / 2) * sx, oy + (y + h / 2) * sy
    rx, ry = w * sx / 2, h * sy / 2
    rect = shape["geometry"] == "rect"
    if stage == "parent":
        dx, dy = np.abs((xx - cx) / max(1.0, rx)), np.abs((yy - cy) / max(1.0, ry))
        dist = np.maximum(dx, dy) if rect else np.hypot(dx, dy)
        soft = 1 / (1 + np.exp(np.clip(8 * (dist - 1), -60, 60)))
        return soft.reshape(28, 8, 28, 8).max((1, 3))
    if rect and stage != "landmark":
        mask = (xx >= cx - rx) & (xx < cx + rx) & (yy >= cy - ry) & (yy < cy + ry)
    elif rect:
        mask = (np.abs(xx - cx) <= rx) & (np.abs(yy - cy) <= ry)
    else:
        mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
    side = xx.shape[1] // 16
    return (mask & content).reshape(16, side, 16, side).mean((1, 3)).astype(np.float32)


def spatial_targets(stage, annotations, absent, view, image_hw, crop=None, *, valid_box=None):
    """Build targets for one reference image. Boxes use normalized native xywh."""
    if stage not in {"fetal", "parent", "landmark", "locator"} or view not in range(5):
        raise ValueError("Unknown stage or view")
    if valid_box is not None and stage != "parent":
        raise ValueError("Only the ConvNeXt parent-map targets use an externally specified canvas")
    h, w = map(int, image_hw)
    known = set(VIEW_SLOTS[view])
    shapes = {int(row["slot"]): row for row in annotations}
    if (
        len(shapes) != len(annotations)
        or not (set(shapes) | set(absent)) <= known
        or set(shapes) & set(absent)
    ):
        raise ValueError("Duplicate, incompatible or simultaneously present/absent anatomical slot")
    for shape in shapes.values():
        box = np.asarray(shape["box"], dtype=np.float64)
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or np.any(box < 0)
            or np.any(box[2:] <= 0)
            or np.any(box[:2] + box[2:] > 1.000001)
            or shape["geometry"] not in {"rect", "ellipse"}
        ):
            raise ValueError("Invalid normalized anatomical box")
    if stage == "landmark" and crop is None:
        return np.zeros((15, 16, 16), np.float32), np.zeros(15, bool)
    if crop is None:
        crop = (0, 0, w, h)
    coords, geometry = _coordinates((h, w), crop, 4 if stage == "landmark" else 1, valid_box)
    if stage == "fetal":
        shape = shapes.get(FETAL_SLOTS[view])
        if shape is None or shape["geometry"] != "rect":
            raise ValueError("Fetal head requires the fetal-region rectangle")
        x, y, bw, bh = shape["box"]
        return _raster(shape, coords, geometry, stage), np.array([x, y, x + bw, y + bh], np.float32)
    channels, grid = (3, 16) if stage == "locator" else (15, 28 if stage == "parent" else 16)
    targets = np.zeros((channels, grid, grid), np.float32)
    valid = np.zeros(channels, bool)
    selected = VIEW_SLOTS[view] if stage == "parent" else (PARENTS[view], *LEAVES[view])
    if stage == "locator":
        selected = LEAVES[view]
    for i, slot in enumerate(selected):
        channel = i if stage == "locator" else slot
        if slot in shapes:
            target = _raster(shapes[slot], coords, geometry, stage)
            if stage == "parent" or target.max() > 0:
                targets[channel] = target / target.max() if stage == "locator" else target
                valid[channel] = True
        elif slot in absent and stage != "locator":
            valid[channel] = True
    return targets, valid
