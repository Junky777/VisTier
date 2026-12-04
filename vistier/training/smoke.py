"""Generate numeric training fixtures in an empty directory. These are not study data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .candidates import make_candidates, regular_grid
from .data import temporal_labels
from .targets import spatial_targets, VIEW_SLOTS


def write_fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Choose an empty fixture directory")
    rng = np.random.default_rng(17)
    case_ids = ["example_a", "example_b", "example_c", "example_d", "example_e", "example_v"]
    intervals = [[4 * i, 4 * i + 2] for i in range(5)]
    rows = []
    windows = []
    valid_cases = {case_ids[0], case_ids[-1]}
    for j, case in enumerate(case_ids):
        split = "validation" if j == 5 else "train"
        annotations = [
            [
                {
                    "slot": k,
                    "geometry": "rect" if k in (0, 4, 7, 10, 13) else "ellipse",
                    "box": [0.2, 0.15, 0.55, 0.65],
                }
                for k in slots
            ]
            for slots in VIEW_SLOTS
        ]
        rows.append(
            dict(
                id=case,
                patient=case,
                split=split,
                frame_count=24,
                fps=10,
                intervals=intervals,
                reference=[a + 1 for a, _ in intervals],
                annotations=annotations,
                absent=[[] for _ in intervals],
            )
        )
        fold = "validation" if j == 5 else str(j)
        for v, (a, b) in enumerate(intervals):
            windows.append(
                dict(
                    id=case,
                    view=v,
                    start_frame=a,
                    end_frame=b,
                    start_s=a / 10,
                    end_s=(b + 0.5) / 10,
                    fold=fold,
                    model_id="model_" + fold,
                )
            )
    folds = {
        str(i): {
            "model_id": "model_" + str(i),
            "fit_patients": [p for p in case_ids[:5] if p != case],
            "held_out_patients": [case],
        }
        for i, case in enumerate(case_ids[:5])
    }
    provenance = {
        "folds": folds,
        "validation": {"model_id": "model_validation", "fit_patients": case_ids[:5]},
    }
    candidates, skipped = make_candidates(rows, provenance, windows)
    assert not skipped
    (root / "five_folds.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (root / "manifest_folds.json").write_text(json.dumps({"cases": rows}, indent=2), encoding="utf-8")
    with (root / "prediction_windows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=windows[0])
        writer.writeheader()
        writer.writerows(windows)
    rows = [r for r in rows if r["id"] in valid_cases]
    (root / "manifest.json").write_text(json.dumps({"cases": rows}, indent=2), encoding="utf-8")
    candidates = [r for r in candidates if r["id"] in valid_cases]
    with (root / "candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=candidates[0])
        writer.writeheader()
        writer.writerows(candidates)

    def noise(shape):
        return rng.normal(0, 0.1, shape).astype(np.float16)

    def store(stage, case, **arrays):
        folder = root / "cache" / stage
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / (case + ".npz"), **arrays)

    for row in rows:
        case, split = row["id"], row["split"]
        grid = regular_grid(row["frame_count"], row["fps"])
        labels = temporal_labels(row, grid)
        rgb = rng.integers(0, 256, (6, 224, 224, 3), dtype=np.uint8)
        store("convnext", case, rgb=rgb, labels=np.arange(6), reference_rgb=rgb[:5])
        tokens = noise((5, 256, 1024))
        targets = {}
        for stage in ("fetal", "parent", "landmark", "locator"):
            maps, mask = zip(
                *(
                    spatial_targets(stage, ann, [], vi, (64, 80), (0, 0, 80, 64))
                    for vi, ann in enumerate(row["annotations"])
                )
            )
            targets[stage] = (np.stack(maps), np.stack(mask))
        store(
            "fetal",
            case,
            tokens=tokens,
            target=targets["fetal"][0],
            boxes=targets["fetal"][1],
            image_hw=np.array([64, 80]),
        )
        if split == "train":
            store(
                "parent",
                case,
                fine=noise((5, 192, 28, 28)),
                coarse=noise((5, 384, 14, 14)),
                target=targets["parent"][0],
                valid=targets["parent"][1],
            )
            store(
                "landmark",
                case,
                tokens=tokens,
                target=targets["landmark"][0],
                valid=targets["landmark"][1],
            )
        extra = (
            dict(ref_tokens=tokens, ac_target=targets["locator"][0], ac_valid=targets["locator"][1])
            if split == "train"
            else {}
        )
        store(
            "locator",
            case,
            global_features=noise((len(grid), 768)),
            tokens=noise((len(grid), 256, 1024)),
            frames=grid,
            labels=labels,
            **extra,
        )
        items = [r for r in candidates if r["id"] == case]
        views = np.array([r["view"] for r in items])
        frames = np.array([r["frame"] for r in items])
        obs = np.array([r["observed"] for r in items], dtype=bool)
        n = len(items)
        extra = {"dino": rng.uniform(0.05, 0.95, n).astype(np.float32)} if split == "validation" else {}
        store(
            "ranker",
            case,
            global_features=noise((n, 768)),
            parent_mean=noise((n, 1024)),
            landmark_cells=noise((n, 3, 4, 1024)),
            peak_probs=rng.random((n, 3)).astype(np.float32),
            parent_valid=np.ones(n, bool),
            view=views,
            frame=frames,
            observed=obs,
            **extra,
        )
    print(f"Generated synthetic training caches at {root} (example numbers only).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write_fixture(parser.parse_args().directory)
