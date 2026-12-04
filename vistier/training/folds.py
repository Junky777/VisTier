"""Plan patient-disjoint training folds for an external proposal generator."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_cases


def make_folds(cases, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    training = [r for r in cases if r["split"] == "train"]
    groups = np.asarray([r["patient"] for r in training])
    if len(set(groups)) < 5:
        raise ValueError("Five-fold cross-fitting needs at least five independent training patients")
    strata = [r.get("stratum", "all") for r in training]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    records = {}
    for fold, (fit, held) in enumerate(splitter.split(np.zeros(len(groups)), strata, groups)):
        if not len(held) or set(groups[held]) & set(groups[fit]):
            raise ValueError("Empty or overlapping fold")
        records[str(fold)] = {
            "fit_patients": sorted(set(groups[fit])),
            "held_out_patients": sorted(set(groups[held])),
            "model_id": "",
        }
    return {"folds": records, "validation": {"fit_patients": sorted(set(groups)), "model_id": ""}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260929)
    args = parser.parse_args()
    result = make_folds(load_cases(args.manifest), args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(
        "Fold plan saved. Record each fitted model identifier in the plan before importing its predictions."
    )
