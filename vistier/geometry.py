"""Sampling, crop geometry, landmark pooling and ordered interval decoding."""

import cv2
import numpy as np


VIEWS = ("ABD", "4CH", "LVOT", "RVOT", "3VT")
PARENT_CHANNELS = (0, 5, 8, 11, 13)
LANDMARK_CHANNELS = ((1, 2, 3), (6,), (9,), (12,), (14,))


def sampling_grid(frame_count, fps, hz=10.0):
    if frame_count <= 0 or not np.isfinite(fps) or fps <= 0 or hz <= 0:
        raise ValueError("A video must have a positive frame count and frame rate.")
    frames = np.unique(np.rint(np.arange(0, frame_count / fps, 1 / hz) * fps).astype(np.int64))
    return frames[frames < frame_count]


def letterbox(rgb, *, full_locator_frame=False):
    height, width = rgb.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("Empty crop")
    scale = 224 / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (224 - w) // 2, (224 - h) // 2
    canvas = np.zeros((224, 224, 3), np.uint8)
    interpolation = cv2.INTER_AREA if full_locator_frame or scale < 1 else cv2.INTER_LINEAR
    canvas[y : y + h, x : x + w] = cv2.resize(rgb, (w, h), interpolation=interpolation)
    return canvas, (x, y, w, h)


def _largest_component(probability):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (probability >= 0.5).astype(np.uint8), connectivity=8
    )
    if count < 2:
        return None
    y, x = np.where(labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    return x.min(), y.min(), x.max() + 1, y.max() + 1


def _box_relative(grid_bounds, stride, valid_box):
    x, y, w, h = valid_box
    l, t, r, b = grid_bounds
    return np.clip(
        [(stride * l - x) / w, (stride * t - y) / h, (stride * r - x) / w, (stride * b - y) / h], 0, 1
    )


def _native_box(relative, width, height):
    l, t, r, b = relative
    return (
        max(0, int(np.floor(l * width))),
        max(0, int(np.floor(t * height))),
        min(width, int(np.ceil(r * width))),
        min(height, int(np.ceil(b * height))),
    )


def fetal_crop_box(probability, valid_box, width, height):
    """Return native (left, top, right, bottom), plus whether the full frame was used."""
    full = (0, 0, width, height)
    component = _largest_component(probability)
    if component is None:
        return full, True
    l, t, r, b = _box_relative(component, 14, valid_box)
    if min(r - l, b - t) < 0.1:
        return full, True
    cx, cy = (l + r) / 2, (t + b) / 2
    w, h = (r - l) * 1.15, (b - t) * 1.15
    box = _native_box(np.clip([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 0, 1), width, height)
    return (full, True) if min(box[2] - box[0], box[3] - box[1]) < 4 else (box, False)


def parent_crop_box(mask, valid_box, width, height):
    """The parent predictor uses the extent of all foreground cells in its channel."""
    y, x = np.where(mask)
    if not len(x):
        return None
    relative = _box_relative((x.min(), y.min(), x.max() + 1, y.max() + 1), 8, valid_box)
    box = _native_box(relative, width, height)
    return box if min(box[2] - box[0], box[3] - box[1]) >= 3 else None


def quadrant_weights(probability):
    """Normalized probability-weighted patch areas for TL, TR, BL and BR."""
    p = np.asarray(probability, dtype=np.float64).reshape(16, 16)
    box = _largest_component(p)
    if box is None:
        y, x = np.unravel_index(p.argmax(), p.shape)
        box = max(0, x - 1), max(0, y - 1), min(16, x + 2), min(16, y + 2)
    l, t, r, b = box
    axis = np.arange(16)
    quadrants = []
    for row in range(2):
        for col in range(2):
            x0, x1 = l + (r - l) * col / 2, l + (r - l) * (col + 1) / 2
            y0, y1 = t + (b - t) * row / 2, t + (b - t) * (row + 1) / 2
            wx = np.maximum(0, np.minimum(axis + 1, x1) - np.maximum(axis, x0))
            wy = np.maximum(0, np.minimum(axis + 1, y1) - np.maximum(axis, y0))
            weights = (wy[:, None] * wx[None, :]) * np.maximum(p, 1e-8)
            quadrants.append((weights / weights.sum()).reshape(256))
    return np.asarray(quadrants, np.float32)


def ordered_intervals(probabilities, frame_indices, fps, duration):
    """Decode five ordered views, two mandatory transitions per view and gaps between views."""
    p = np.asarray(probabilities, dtype=np.float32)
    ix = np.asarray(frame_indices)
    if p.shape != (len(ix), 6) or not len(ix) or not np.isfinite(p).all():
        raise ValueError("Expected finite [T,6] view/background probabilities.")
    if (
        np.any(p < 0)
        or np.any(p > 1)
        or not np.allclose(p.sum(1), 1, atol=1e-4)
        or np.any(np.diff(ix) <= 0)
    ):
        raise ValueError("Invalid probabilities or non-increasing source frame indices.")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video timebase.")
    # A view enters two non-repeating states then a repeating state; each intermediate
    # background state permits one or more grid frames. The ends may omit background.
    state_views = np.array([-1] + [v for i in range(5) for v in (i, i, i, -1)])
    stay = np.array([True] + [s for _ in range(5) for s in (False, False, True, True)])
    odds = np.log(p[:, :5] + 1e-7) - np.log(p[:, 5:6] + 1e-7)
    emissions = np.zeros((len(ix), len(state_views)), np.float32)
    use = state_views >= 0
    emissions[:, use] = odds[:, state_views[use]]
    scores = np.full(len(state_views), -np.inf)
    scores[:2] = [0.0, emissions[0, 1]]
    previous = np.zeros((len(ix), len(scores)), np.int16)
    states = np.arange(len(scores))
    for ti in range(1, len(ix)):
        hold = np.where(stay, scores, -np.inf)
        advance = np.r_[-np.inf, scores[:-1]]
        move = (~stay) | (advance > hold)
        previous[ti] = np.where(move, states - 1, states)
        scores = np.maximum(hold, advance) + emissions[ti]
    state = len(scores) - 2 if scores[-2] > scores[-1] else len(scores) - 1
    if not np.isfinite(scores[state]):
        raise ValueError("Too few sampled frames for five ordered views and the required gaps.")
    path = np.empty(len(ix), dtype=int)
    for ti in range(len(ix) - 1, -1, -1):
        path[ti] = state_views[state]
        state = previous[ti, state]
    intervals = []
    for i, view in enumerate(VIEWS):
        span = np.flatnonzero(path == i)
        a, b = int(ix[span[0]]), int(ix[span[-1]])
        intervals.append(
            dict(
                view=view,
                start_frame=a,
                end_frame=b,
                start_s=max(0.0, a / fps - 0.05),
                end_s=min(duration, b / fps + 0.05),
            )
        )
    return intervals
