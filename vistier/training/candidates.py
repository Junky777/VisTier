"""Combine predictions for held-out training patients and fixed validation windows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..geometry import sampling_grid as regular_grid
from .data import load_cases


def make_candidates(cases, provenance, predictions):
    """Accept only predictions from the specified split; never expand a window."""
    by_id = {row["id"]: row for row in cases}
    all_train = {row["patient"] for row in cases if row["split"] == "train"}
    held_out = {}
    folds = provenance["folds"]
    if set(folds) != {str(i) for i in range(5)}:
        raise ValueError("Five out-of-fold model entries (keys 0 through 4) are required")
    for fold, record in folds.items():
        fit, held = set(record["fit_patients"]), set(record["held_out_patients"])
        if (
            not held
            or not fit
            or fit & held
            or fit | held != all_train
            or held & set(held_out)
            or not str(record.get("model_id", "")).strip()
        ):
            raise ValueError(
                "Fold fit and held-out patient groups must partition all training patients"
            )
        held_out.update({p: fold for p in held})
    if set(held_out) != all_train:
        raise ValueError("Every training patient must appear in exactly one held-out fold")
    validation = provenance["validation"]
    if set(validation["fit_patients"]) != all_train or not str(validation.get("model_id", "")).strip():
        raise ValueError("The validation locator must have been fitted on training patients only")
    models = [record["model_id"] for record in folds.values()] + [validation["model_id"]]
    if len(set(models)) != len(models):
        raise ValueError(
            "Each fit, including the fixed validation locator, needs a distinct identifier"
        )
    windows = {}
    for rec in predictions:
        key = (rec["id"], int(rec["view"]))
        if key in windows or key[0] not in by_id or key[1] not in range(5):
            raise ValueError("Duplicate or unrecognized case/view window")
        windows[key] = rec
    if len(windows) != 5 * len(cases):
        raise ValueError("Supply all five predicted windows per sweep, including missed references")
    output, skipped = [], 0
    for row in cases:
        fps, count, split = float(row["fps"]), row["frame_count"], row["split"]
        grid = regular_grid(count, fps)
        for view, reference in enumerate(row["reference"]):
            win = windows[row["id"], view]
            fold = held_out[row["patient"]] if split == "train" else "validation"
            expected = folds[fold] if split == "train" else validation
            if win["fold"] != fold or win["model_id"] != expected["model_id"]:
                raise ValueError("Model or held-out fold does not match declared training provenance")
            start, end = int(win["start_frame"]), int(win["end_frame"])
            if not 0 <= start <= end < count:
                raise ValueError("Window frame bounds outside sweep")
            if split == "train":
                pool = grid[(grid >= start) & (grid <= end)]
                if not start <= reference <= end:
                    skipped += 1
                    continue
                others = pool[pool != reference]
                offsets = np.rint(np.linspace(0, len(others) - 1, min(8, len(others)))).astype(int)
                indices = np.unique(np.append(others[offsets], reference))
            else:
                start_s, end_s = float(win["start_s"]), float(win["end_s"])
                if not 0 <= start_s <= end_s <= count / fps + 1e-7:
                    raise ValueError("Invalid continuous validation interval")
                indices = grid[(grid / fps >= start_s - 1e-7) & (grid / fps <= end_s + 1e-7)]
                if not len(indices):
                    raise ValueError("Validation prediction contains no 10 Hz frame")
            for frame in indices:
                output.append(
                    {
                        "id": row["id"],
                        "view": view,
                        "frame": int(frame),
                        "observed": int(split == "train" and frame == reference),
                        "split": split,
                    }
                )
    return output, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "folds", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--windows", type=Path, nargs="+", required=True, help="One combined CSV or one CSV per fold"
    )
    args = parser.parse_args()
    with args.folds.open(encoding="utf-8") as stream:
        provenance = json.load(stream)
    predictions = []
    for path in args.windows:
        with path.open(encoding="utf-8", newline="") as stream:
            predictions.extend(csv.DictReader(stream))
    result, skipped = make_candidates(load_cases(args.manifest), provenance, predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "view", "frame", "observed", "split"])
        writer.writeheader()
        writer.writerows(result)
    print(
        f"{len(result)} candidates. Excluded {skipped} training sweep/view pairs with an out-of-window reference."
    )


if __name__ == "__main__":
    main()
