"""Run frozen VisTier models on native video frames."""

from contextlib import nullcontext
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch

from .geometry import (
    VIEWS,
    PARENT_CHANNELS,
    LANDMARK_CHANNELS,
    sampling_grid,
    letterbox,
    fetal_crop_box,
    parent_crop_box,
    quadrant_weights,
    ordered_intervals,
)
from .weights import FetalCLIP, load_components


class VisualFeatures:
    """Frozen visual operations usable independently when preparing training examples."""

    def __init__(
        self,
        visual,
        fetal_region=None,
        parent_encoder=None,
        parent_region=None,
        landmark=None,
        *,
        device="cuda",
        batch_size=8,
    ):
        self.visual = visual
        self.fetal_region = fetal_region
        self.parent_encoder = parent_encoder
        self.parent_region = parent_region
        self.landmark = landmark
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

    def _autocast(self):
        return (
            torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else nullcontext()
        )

    def _batch(self, images, *, pad_last=True):
        count = len(images)
        buffer = np.zeros((self.batch_size if pad_last else count, 224, 224, 3), np.uint8)
        values = np.asarray(images)
        if values.dtype != np.uint8 or values.shape != (count, 224, 224, 3):
            raise ValueError("Expected 224 x 224 RGB uint8 images")
        buffer[:count] = values
        return torch.from_numpy(buffer).to(self.device)

    @torch.inference_mode()
    def encode(self, images, *, pad_last=True):
        """Return global and patch tensors for a nonempty batch of letterboxed images."""
        if not len(images):
            raise ValueError("An empty image batch cannot be encoded")
        global_features, patch_features = [], []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            with self._autocast():
                g, patches = self.visual(self._batch(batch, pad_last=pad_last))
            global_features.append(g[: len(batch)].float())
            patch_features.append(patches[: len(batch)].float())
        return torch.cat(global_features), torch.cat(patch_features)

    @torch.inference_mode()
    def fetal_boxes(self, tokens, valid_box, width, height):
        """Return a list of (native xyxy, used_full_frame) pairs."""
        bounds = []
        for block in tokens.split(self.batch_size):
            probability = (
                self.fetal_region(block.to(self.device).half().float()).sigmoid().cpu().numpy()
            )
            bounds.extend(fetal_crop_box(p, valid_box, width, height) for p in probability)
        return bounds

    @torch.inference_mode()
    def parent_boxes(self, images, valid_box, width, height):
        """Return the five view-dependent native crop boxes per full-frame image."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        result = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            x = self._batch(batch).permute(0, 3, 1, 2).float() / 255.0
            with self._autocast():
                fine, coarse = self.parent_encoder((x - mean) / std)
                masks = self.parent_region(fine, coarse).sigmoid().ge(0.5).cpu().numpy()
            for mask in masks[: len(batch)]:
                result.append(
                    [parent_crop_box(mask[c], valid_box, width, height) for c in PARENT_CHANNELS]
                )
        return result

    @torch.inference_mode()
    def structure_features(self, tokens, view_indices):
        """Read the parent mean, three landmark slots x four cells and peak probabilities."""
        if len(tokens) != len(view_indices):
            raise ValueError("A view index is required for each crop")
        means = tokens.float().mean(dim=1)
        cells = means.new_zeros((len(tokens), 3, 4, 1024))
        confidence = means.new_zeros((len(tokens), 3))
        for start in range(0, len(tokens), self.batch_size):
            block = tokens[start : start + self.batch_size].float()
            maps = self.landmark(block).sigmoid().flatten(2)
            for j, view in enumerate(view_indices[start : start + len(block)]):
                for s, channel in enumerate(LANDMARK_CHANNELS[int(view)]):
                    field = maps[j, channel]
                    weights = torch.from_numpy(quadrant_weights(field.cpu().numpy())).to(block.device)
                    cells[start + j, s] = (weights @ block[j]).half().float()
                    confidence[start + j, s] = field.max()
        return means, cells, confidence


def decode_video(path, sampling_hz):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError("Cannot open the input video")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        indices = sampling_grid(frame_count, fps, sampling_hz)
        if not len(indices):
            raise ValueError("Video has no samples")
        target = set(indices)
        native, squares = [], []
        for frame in range(frame_count):
            if not cap.grab():
                raise OSError(f"Video decoding stopped before frame {frame}")
            if frame in target:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise OSError(f"Cannot retrieve source frame {frame}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image, valid_box = letterbox(rgb, full_locator_frame=True)
                native.append(rgb)
                squares.append(image)
        if cap.grab() or len(native) != len(indices):
            raise OSError("Decoded frame count differs from the video header")
    finally:
        cap.release()
    return native, squares, valid_box, indices, fps, frame_count


class VideoPipeline:
    def __init__(self, components, visual, *, device="cuda", batch_size=8):
        self.models = components
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.features = VisualFeatures(
            visual,
            components["fetal_region"],
            components["parent_encoder"],
            components["parent_region"],
            components["landmark"],
            device=device,
            batch_size=batch_size,
        )

    def _locate(self, native, squares, valid_box, indices, fps, duration):
        global_features, fetal_tokens = [], []
        height, width = native[0].shape[:2]
        for start in range(0, len(native), self.batch_size):
            rgb = native[start : start + self.batch_size]
            g, patches = self.features.encode(squares[start : start + self.batch_size])
            bounds = self.features.fetal_boxes(patches, valid_box, width, height)
            crops = [letterbox(im[t:b, l:r])[0] for im, ((l, t, r, b), _) in zip(rgb, bounds)]
            _, local = self.features.encode(crops)
            global_features.append(g)
            fetal_tokens.append(local.half())
        global_features = torch.cat(global_features)
        logits, _ = self.models["locator"](global_features, torch.cat(fetal_tokens).float())
        probabilities = logits[-1, 0].softmax(dim=0).T.cpu().numpy()
        return global_features, ordered_intervals(probabilities, indices, fps, duration)

    def _rank(self, native, squares, valid_box, indices, global_features, intervals, fps):
        pairs = []
        for v, row in enumerate(intervals):
            positions = np.flatnonzero((indices >= row["start_frame"]) & (indices <= row["end_frame"]))
            pairs.extend((v, int(k)) for k in positions)
        grid_ids = sorted({k for _, k in pairs})
        height, width = native[0].shape[:2]
        if max(height, width) < 224:
            # Regular locator frames use area interpolation even on enlargement.
            # The ranker's frame preprocessing uses linear interpolation in this case.
            squares = list(squares)
            for start in range(0, len(grid_ids), self.batch_size):
                ix = grid_ids[start : start + self.batch_size]
                resized = [letterbox(native[k])[0] for k in ix]
                rank_globals, _ = self.features.encode(resized)
                global_features[ix] = rank_globals
                for k, image in zip(ix, resized):
                    squares[k] = image
        boxes = dict(
            zip(
                grid_ids,
                self.features.parent_boxes([squares[k] for k in grid_ids], valid_box, width, height),
            )
        )
        n = len(pairs)
        parent = global_features.new_zeros((n, 1024))
        cells = global_features.new_zeros((n, 3, 4, 1024))
        peaks = global_features.new_zeros((n, 3))
        valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        crops, positions = [], []
        for i, (v, k) in enumerate(pairs):
            box = boxes[k][v]
            if box is not None:
                l, t, r, b = box
                crops.append(letterbox(native[k][t:b, l:r])[0])
                positions.append(i)
        for start in range(0, len(positions), self.batch_size):
            ix = positions[start : start + self.batch_size]
            _, tokens = self.features.encode(crops[start : start + self.batch_size])
            p, z, confidence = self.features.structure_features(tokens, [pairs[i][0] for i in ix])
            parent[ix], cells[ix], peaks[ix], valid[ix] = p, z, confidence, True
        view = torch.tensor([v for v, _ in pairs], device=self.device)
        grid = torch.tensor([k for _, k in pairs], device=self.device)
        values = []
        for start in range(0, n, 256):
            s = slice(start, start + 256)
            values.append(
                self.models["ranker"](
                    global_features[grid[s]], parent[s], cells[s], peaks[s], valid[s], view[s]
                )
            )
        scores = torch.cat(values).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite candidate scores")
        images = {}
        for v, row in enumerate(intervals):
            ix = np.flatnonzero(np.fromiter((a == v for a, _ in pairs), dtype=bool, count=n))
            selected = int(ix[scores[ix].argmax()])
            k = pairs[selected][1]
            frame = int(indices[k])
            images[row["view"]] = native[k]
            row.update(
                selected_frame=frame,
                selected_s=frame / fps,
                score=float(scores[selected]),
                candidates=len(ix),
            )
        return images

    @torch.inference_mode()
    def predict(self, video):
        """Return five intervals and five original-resolution RGB frames from one video."""
        native, squares, valid, indices, fps, count = decode_video(video, 10)
        g, intervals = self._locate(native, squares, valid, indices, fps, count / fps)
        images = self._rank(native, squares, valid, indices, g, intervals, fps)
        return dict(sampling_hz=10, source_fps=fps, source_frame_count=count, views=intervals), images


def load_pipeline(weights, *, device="cuda", mstcn_source=None, fetalclip=None, batch_size=8):
    folder = Path(weights)
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda") or (dev.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable inference device: {dev}")
    torch.backends.mha.set_fastpath_enabled(False)
    models = load_components(folder, mstcn_source or folder / "model.py", dev)
    visual = FetalCLIP(fetalclip or folder / "FetalCLIP_weights.pt").to(dev).eval()
    return VideoPipeline(models, visual, device=dev, batch_size=batch_size)


def save_predictions(output, prediction, images):
    """Publish a complete result directory; retain existing results on failure."""
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for view in VIEWS:
            ok, encoded = cv2.imencode(
                ".png", cv2.cvtColor(images[view], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3]
            )
            if not ok:
                raise OSError(f"Cannot encode the {view} image")
            (stage / (view + ".png")).write_bytes(encoded.tobytes())
        (stage / "predictions.json").write_text(
            json.dumps(prediction, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        if output.is_dir():
            output.rmdir()
        stage.rename(output)
