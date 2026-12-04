"""Build stage-specific training inputs from user-supplied videos and annotations."""

import argparse
import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from ..geometry import PARENT_CHANNELS, letterbox, parent_crop_box, sampling_grid
from ..inference import VisualFeatures
from ..weights import FetalCLIP, new_component
from .data import load_cases, temporal_labels
from .fit import image_tensor
from .targets import spatial_targets


def cpu_array(tensor, dtype=None):
    result = tensor.detach().cpu().numpy()
    return result.astype(dtype, copy=False) if dtype is not None else result


def read_frames(path, row, wanted):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if count != row["frame_count"] or abs(fps - row["fps"]) > 0.001:
            raise ValueError(f"Video metadata disagrees with the manifest for {row['id']}")
        targets = set(map(int, wanted))
        if any(frame < 0 or frame >= count for frame in targets):
            raise ValueError("Requested frame is outside the video")
        images = {}
        for index in range(max(targets, default=-1) + 1):
            if not capture.grab():
                raise OSError(f"Video ended before frame {index}")
            if index in targets:
                ok, bgr = capture.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode frame {index}")
                images[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return images
    finally:
        capture.release()


def reference_images(folder, row, decoded):
    paths = row.get("reference_images")
    if paths is None:
        return [decoded[index] for index in row["reference"]]
    if len(paths) != 5:
        raise ValueError("reference_images requires one image path per view")
    images = []
    for path in paths:
        image = cv2.imdecode(np.fromfile(folder / path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot read reference image {path}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return images


def area_canvas(rgb, valid=None):
    if valid is None:
        _, valid = letterbox(rgb)
    x, y, w, h = valid
    canvas = np.zeros((224, 224, 3), dtype=np.uint8)
    canvas[y : y + h, x : x + w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    return canvas


def load_stage_model(role, path, device):
    if not path:
        raise ValueError(f"Supply --{role.replace('_', '-')} for this stage")
    module = new_component(role)
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, weights_only=True, map_location="cpu")["model"]
    if role == "parent_encoder":
        # Adaptation trains the complete classifier. The region head uses stages 0–2.
        state = {k: state[k] for k in module.state_dict()}
    module.load_state_dict(state, strict=True)
    return module.to(device).eval().requires_grad_(False)


def make_features(args):
    visual = None
    if args.stage in {"fetal", "landmark", "locator", "ranker"}:
        if not args.fetalclip:
            raise ValueError("Supply the authors' --fetalclip checkpoint")
        visual = FetalCLIP(args.fetalclip).to(args.device).eval()
    required = {
        "convnext": (),
        "fetal": (),
        "parent": ("parent_encoder",),
        "landmark": ("parent_encoder", "parent_region"),
        "locator": ("fetal_region",),
        "ranker": ("parent_encoder", "parent_region", "landmark"),
    }
    components = {
        role: load_stage_model(role, getattr(args, role), args.device) for role in required[args.stage]
    }
    return VisualFeatures(visual, **components, device=args.device, batch_size=args.batch_size)


def case_annotations(row):
    annotations = row.get("annotations")
    absent = row.get("absent", [[], [], [], [], []])
    if annotations is None or len(annotations) != 5 or len(absent) != 5:
        raise ValueError(f"Supply spatial annotations for each view of {row['id']}")
    return annotations, absent


def regional_reference_cache(stage, row, refs, features, video_valid):
    annotations, absent = case_annotations(row)
    fields = defaultdict(list)
    if stage in {"fetal", "locator"}:
        squares, valid_boxes = zip(*(letterbox(im) for im in refs))
        _, full_tokens = features.encode(squares, pad_last=False)
        if stage == "locator":
            ref_bounds, ref_crops = [], []
            for i, (image, valid) in enumerate(zip(refs, valid_boxes)):
                h, w = image.shape[:2]
                box = features.fetal_boxes(full_tokens[i : i + 1], valid, w, h)[0][0]
                x, y, right, bottom = box
                ref_bounds.append(box)
                ref_crops.append(letterbox(image[y:bottom, x:right])[0])
            _, ref_tokens = features.encode(ref_crops, pad_last=False)
    if stage in {"parent", "landmark"}:
        inputs = np.stack([area_canvas(im, video_valid) for im in refs])
        with features._autocast():
            fine, coarse = features.parent_encoder(image_tensor(inputs, features.device))
        fine, coarse = fine.half(), coarse.half()
        if stage == "landmark":
            masks = features.parent_region(fine.float(), coarse.float()).sigmoid().ge(0.5).cpu().numpy()
    for view, rgb in enumerate(refs):
        h, w = rgb.shape[:2]
        target_args = (annotations[view], absent[view], view, (h, w))
        if stage == "fetal":
            target, box = spatial_targets(stage, *target_args)
            fields["tokens"].append(cpu_array(full_tokens[view], np.float16))
            fields["target"].append(target)
            fields["boxes"].append(box)
            fields["image_hw"].append((h, w))
        elif stage == "parent":
            target, mask = spatial_targets(stage, *target_args, valid_box=video_valid)
            fields["fine"].append(cpu_array(fine[view]))
            fields["coarse"].append(cpu_array(coarse[view]))
            fields["target"].append(target)
            fields["valid"].append(mask)
        else:
            if stage == "locator":
                box = ref_bounds[view]
                tokens = cpu_array(ref_tokens[view], np.float16)
            else:
                box = parent_crop_box(masks[view, PARENT_CHANNELS[view]], video_valid, w, h)
                tokens = np.zeros((256, 1024), dtype=np.float16)
                if box is not None:
                    x, y, right, bottom = box
                    _, local = features.encode([letterbox(rgb[y:bottom, x:right])[0]])
                    tokens = cpu_array(local[0], np.float16)
            target, mask = spatial_targets(stage, *target_args, crop=box)
            names = (
                ("ref_tokens", "ac_target", "ac_valid")
                if stage == "locator"
                else ("tokens", "target", "valid")
            )
            for name, value in zip(names, (tokens, target, mask)):
                fields[name].append(value)
    return {name: np.stack(values) for name, values in fields.items()}


def locator_cache(row, frames, decoded, features):
    globals_, crops = [], []
    for start in range(0, len(frames), features.batch_size):
        images = [decoded[int(i)] for i in frames[start : start + features.batch_size]]
        h, w = images[0].shape[:2]
        squares, valid = zip(*(letterbox(im, full_locator_frame=True) for im in images))
        global_features, patches = features.encode(squares, pad_last=False)
        boxes = features.fetal_boxes(patches, valid[0], w, h)
        regions = [letterbox(im[y:b, x:r])[0] for im, ((x, y, r, b), _) in zip(images, boxes)]
        _, tokens = features.encode(regions, pad_last=False)
        globals_.append(cpu_array(global_features))
        crops.append(cpu_array(tokens, np.float16))
    return dict(
        global_features=np.concatenate(globals_),
        tokens=np.concatenate(crops),
        frames=frames,
        labels=temporal_labels(row, frames),
    )


def ranker_cache(row, pairs, decoded, refs, features, scorer):
    n = len(pairs)
    views = np.asarray([p[0] for p in pairs], np.int64)
    frames = np.asarray([p[1] for p in pairs], np.int64)
    data = dict(
        view=views,
        frame=frames,
        observed=np.asarray([p[2] for p in pairs], bool),
        global_features=np.zeros((n, 768), np.float32),
        parent_mean=np.zeros((n, 1024), np.float32),
        landmark_cells=np.zeros((n, 3, 4, 1024), np.float16),
        peak_probs=np.zeros((n, 3), np.float32),
        parent_valid=np.zeros(n, bool),
    )
    squares = []
    for start in range(0, n, features.batch_size):
        batch = frames[start : start + features.batch_size]
        images = [decoded[int(i)] for i in batch]
        h, w = images[0].shape[:2]
        canvases, validity = zip(*(letterbox(im) for im in images))
        global_features, _ = features.encode(canvases)
        data["global_features"][start : start + len(batch)] = cpu_array(global_features)
        boxes = features.parent_boxes(canvases, validity[0], w, h)
        crops, selected = [], []
        for j, im in enumerate(images):
            i = start + j
            box = boxes[j][views[i]]
            if box is not None:
                x, y, right, bottom = box
                crops.append(letterbox(im[y:bottom, x:right])[0])
                selected.append(i)
        if selected:
            _, token = features.encode(crops)
            means, cells, peaks = features.structure_features(token, views[selected])
            data["parent_mean"][selected] = cpu_array(means)
            data["landmark_cells"][selected] = cpu_array(cells, np.float16)
            data["peak_probs"][selected] = cpu_array(peaks)
            data["parent_valid"][selected] = True
        if scorer is not None:
            squares.extend(area_canvas(im, validity[j]) for j, im in enumerate(images))
    if row["split"] == "validation":
        if not n or scorer is None:
            raise ValueError("Validation requires candidates and the DINOv2 reference scorer")
        from .reference_dino import reference_scores

        _, valid = letterbox(decoded[int(frames[0])])
        data["dino"] = reference_scores(
            np.stack(squares), np.stack([area_canvas(im, valid) for im in refs]), views, scorer=scorer
        )
    return data


def read_candidates(path, cases):
    if path is None:
        raise ValueError("--candidates is required for the ranker stage")
    by_id = {r["id"]: r for r in cases}
    items = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            case = by_id[record["id"]]
            view, frame, observed = (int(record[k]) for k in ("view", "frame", "observed"))
            key = (case["id"], view, frame)
            if (
                key in seen
                or not 0 <= view < 5
                or not 0 <= frame < case["frame_count"]
                or record["split"] != case["split"]
                or observed != int(case["split"] == "train" and frame == case["reference"][view])
            ):
                raise ValueError("Invalid or duplicate candidate, split, or reference flag")
            seen.add(key)
            items[case["id"]].append((view, frame, observed))
    return {case: sorted(values) for case, values in items.items()}


def write_npz(path, arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
        try:
            np.savez(temp, **arrays)
        except BaseException:
            temp.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.inference_mode()
def run(args):
    cases = load_cases(args.manifest)
    folder = args.manifest.resolve().parent
    stage = args.stage
    torch.backends.mha.set_fastpath_enabled(False)
    if stage in {"parent", "landmark"}:
        cases = [row for row in cases if row["split"] == "train"]
    targets = [args.cache / stage / (row["id"] + ".npz") for row in cases]
    if not args.replace and any(path.exists() for path in targets):
        raise FileExistsError("Stage cache already exists. Use a fresh cache directory or --replace.")
    features = make_features(args)
    pairs, scorer = {}, None
    if stage == "ranker":
        from .reference_dino import DINOReferenceScorer

        if not args.dino_checkpoint:
            raise ValueError("--dino-checkpoint is required for ranker validation")
        scorer = DINOReferenceScorer(
            args.dino_checkpoint, device=args.device, batch_size=args.batch_size
        )
        pairs = read_candidates(args.candidates, cases)
    for row, dest in zip(cases, targets):
        grid = sampling_grid(row["frame_count"], row["fps"])
        reference = row["reference"]
        if stage == "convnext":
            reference = row.get("convnext_reference", reference)
        wanted = set(reference)
        if stage in {"convnext", "locator"}:
            wanted.update(grid)
        if stage == "ranker":
            wanted.update(p[1] for p in pairs.get(row["id"], []))
        decoded = read_frames(folder / row["video"], row, wanted)
        _, video_valid = letterbox(next(iter(decoded.values())))
        if stage == "convnext":
            spans = np.asarray(row.get("convnext_intervals", row["intervals"]))
            labels = np.full(len(grid), 5, np.int64)
            for v, (lo, hi) in enumerate(spans):
                labels[(grid >= lo) & (grid <= hi)] = v
            arrays = dict(
                rgb=np.stack([area_canvas(decoded[i]) for i in grid]),
                labels=labels,
                reference_rgb=np.stack([area_canvas(decoded[i]) for i in reference]),
            )
        elif stage == "locator":
            arrays = locator_cache(row, grid, decoded, features)
            if row["split"] == "train":
                arrays.update(
                    regional_reference_cache(
                        stage, row, reference_images(folder, row, decoded), features, video_valid
                    )
                )
        elif stage == "ranker":
            refs = reference_images(folder, row, decoded) if row["split"] == "validation" else []
            arrays = ranker_cache(
                row,
                pairs.get(row["id"], []),
                decoded,
                refs,
                features,
                scorer if row["split"] == "validation" else None,
            )
        else:
            arrays = regional_reference_cache(
                stage, row, reference_images(folder, row, decoded), features, video_valid
            )
        write_npz(dest, arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("convnext", "fetal", "parent", "landmark", "locator", "ranker")
    )
    for name in ("manifest", "cache"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in (
        "fetalclip",
        "fetal-region",
        "parent-encoder",
        "parent-region",
        "landmark",
        "candidates",
        "dino-checkpoint",
    ):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--replace", action="store_true", help="Replace existing files in this stage cache"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
