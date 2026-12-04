"""Read user-owned sweeps and load one stage's numerical cache at a time."""

import json
import re
from pathlib import Path

import numpy as np
import torch


def load_cases(manifest):
    with Path(manifest).open(encoding="utf-8") as stream:
        rows = json.load(stream)["cases"]
    by_id, patients = {}, {}
    for row in rows:
        case = row["id"]
        if (
            not isinstance(case, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", case)
            or case in by_id
        ):
            raise ValueError("Use unique, anonymous filename-safe case IDs")
        patient, split = row["patient"], row["split"]
        if not isinstance(patient, str) or not patient or split not in {"train", "validation"}:
            raise ValueError("Use a patient-group key and train/validation split for every sweep")
        if patients.setdefault(patient, split) != split:
            raise ValueError("A patient occurs on both sides of the training/validation split")
        fps, count = float(row["fps"]), row["frame_count"]
        if not np.isfinite(fps) or fps <= 0 or not isinstance(count, int) or count <= 0:
            raise ValueError("Invalid frame count or frame rate")
        bounds, refs = np.asarray(row["intervals"]), np.asarray(row["reference"])
        if (
            bounds.shape != (5, 2)
            or refs.shape != (5,)
            or bounds.dtype.kind not in "iu"
            or refs.dtype.kind not in "iu"
        ):
            raise ValueError("Supply five integer intervals and five integer reference frame numbers")
        if (
            (bounds < 0).any()
            or (bounds >= count).any()
            or (bounds[:, 1] < bounds[:, 0]).any()
            or (refs < 0).any()
            or (refs >= count).any()
        ):
            raise ValueError("Reference or interval outside the sweep")
        by_id[case] = row
    if set(patients.values()) != {"train", "validation"}:
        raise ValueError("Both patient-disjoint train and validation sets are required")
    return list(by_id.values())


def load_arrays(cache, stage, row):
    with np.load(Path(cache) / stage / (row["id"] + ".npz"), allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def interval_seconds(row):
    """Use the clinician's timing as recorded, retaining sub-frame precision when supplied."""
    result = np.asarray(
        row.get("interval_seconds", np.asarray(row["intervals"]) / row["fps"]), dtype=float
    )
    duration = row["frame_count"] / row["fps"]
    if (
        result.shape != (5, 2)
        or not np.isfinite(result).all()
        or (result < 0).any()
        or (result[:, 1] < result[:, 0]).any()
        or (result > duration + 1e-7).any()
    ):
        raise ValueError("Invalid annotation times")
    return result


def temporal_labels(row, frames):
    times = np.asarray(frames) / row["fps"]
    labels = np.full(len(times), 5, dtype=np.int64)
    for view, (start, end) in enumerate(interval_seconds(row)):
        labels[(times >= start) & (times < end)] = view
    return labels


def tensor(value, device, dtype=torch.float32):
    return torch.as_tensor(value, device=device, dtype=dtype)


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]
