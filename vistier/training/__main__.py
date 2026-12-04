"""Train a VisTier stage on user-supplied numerical caches."""

import argparse
import csv
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .candidates import regular_grid
from .data import load_cases, temporal_labels
from .fit import Fit


def save(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(record, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def selected_weights(model, stage, epoch, manifest_hash):
    return {
        "stage": stage,
        "epoch": epoch,
        "training_manifest_sha256": manifest_hash,
        "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
    }


def candidate_index(path):
    index = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            index.setdefault((row["id"], row["split"]), []).append(
                (int(row["view"]), int(row["frame"]), int(row["observed"]))
            )
    return index


def check_cache(args, cases):
    stage = args.stage
    index = candidate_index(args.candidates) if stage == "ranker" else {}
    stats = []
    for row in cases:
        if row["split"] == "validation" and stage in {"parent", "landmark"}:
            continue
        path = args.cache / stage / (row["id"] + ".npz")
        info = path.stat()
        stats.append([row["id"], info.st_size, info.st_mtime_ns])
        if stage not in {"ranker", "locator"}:
            continue
        with np.load(path, allow_pickle=False) as data:
            if stage == "locator":
                grid = regular_grid(row["frame_count"], row["fps"])
                if not np.array_equal(data["frames"], grid) or not np.array_equal(
                    data["labels"], temporal_labels(row, grid)
                ):
                    raise ValueError("Temporal cache grid/labels disagree with manifest")
                if row["split"] == "validation" and set(data.files) & {
                    "ref_tokens",
                    "ac_target",
                    "ac_valid",
                }:
                    raise ValueError(
                        "Validation localization cache includes training-only reference features"
                    )
            else:
                expected = index.pop((row["id"], row["split"]), [])
                if not expected and row["split"] == "validation":
                    raise ValueError("Validation case has no candidate windows")
                observed = list(
                    zip(
                        data["view"].tolist(),
                        data["frame"].tolist(),
                        data["observed"].astype(int).tolist(),
                        strict=True,
                    )
                )
                if observed != expected:
                    raise ValueError("Ranker cache does not match the ordered candidate CSV")
    if index:
        raise ValueError("Candidate CSV contains unknown cases or split names")
    return stats


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["convnext", "fetal", "parent", "landmark", "locator", "ranker"])
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/training.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--epochs", type=int, help="Override the configured epoch limit, e.g. for a smoke test"
    )
    p.add_argument("--mstcn-source", type=Path)
    p.add_argument("--candidates", type=Path, help="The CSV produced by vistier.training.candidates")
    p.add_argument("--resume", action="store_true", help="Resume from the last completed epoch")
    p.add_argument(
        "--random-convnext",
        action="store_true",
        help="Offline smoke test only: omit ImageNet initialization",
    )
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.stage == "ranker" and not args.candidates:
        p.error("ranker requires --candidates")
    if args.random_convnext and args.stage != "convnext":
        p.error("--random-convnext only applies to convnext")
    cases = load_cases(args.manifest)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))[args.stage]
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if cfg["epochs"] < 1 or cfg["batch"] < 1:
        p.error("Positive epoch and batch counts are required")
    if args.stage in {"convnext", "landmark", "locator"} and cfg["batch"] != 1:
        p.error("This stage uses one complete sweep per update")
    stats = check_cache(args, cases)
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    signature = hashlib.sha256(
        json.dumps(
            [cfg, args.stage, args.random_convnext, stats, manifest_hash], sort_keys=True
        ).encode()
    ).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    best_file, last_file = args.output / "best.pt", args.output / "last.pt"
    if not args.resume and (best_file.exists() or last_file.exists()):
        p.error("Output already contains checkpoints. Choose a new directory or pass --resume")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    fit = Fit(
        args.stage,
        cfg,
        cases,
        args.cache,
        device,
        args.mstcn_source,
        args.random_convnext or args.resume,
    )
    best, anchor, stale, first = -float("inf"), -float("inf"), 0, 0
    selected = None
    if args.resume:
        state = torch.load(last_file, map_location="cpu", weights_only=True)
        if signature != state["signature"]:
            raise ValueError("Checkpoint does not match the requested stage, data or configuration")
        selected = state["selected"]
        save(best_file, selected)
        fit.model.load_state_dict(state["model"])
        fit.optimizer.load_state_dict(state["optimizer"])
        fit.scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if fit.aux is not None:
            fit.aux.load_state_dict(state["projection"])
            fit.memory.values.copy_(state["memory"])
            fit.memory.valid[:] = state["memory_valid"].numpy()
        best, anchor, stale, first = (state[k] for k in ("best", "anchor", "stale", "epoch"))
    elif args.stage == "ranker":
        best = anchor = fit.validate()
        selected = selected_weights(fit.model, args.stage, 0, manifest_hash)
    for epoch in range(first, cfg["epochs"]):
        if "patience" in cfg and epoch >= cfg["min_epochs"] and stale >= cfg["patience"]:
            break
        loss = fit.train_epoch(epoch)
        score = fit.validate()
        if score is not None and not np.isfinite(score):
            raise FloatingPointError("Validation produced a nonfinite score")
        tolerance = {"convnext": 1e-8, "locator": 1e-12, "ranker": 1e-12}.get(args.stage, 0.0)
        chosen = score is None or score > best + tolerance
        if chosen:
            if score is not None:
                best = score
            selected = selected_weights(fit.model, args.stage, epoch + 1, manifest_hash)
        if score is not None and score > anchor + cfg.get("min_delta", 0):
            anchor, stale = score, 0
        else:
            stale += 1
        state = {
            "model": fit.model.state_dict(),
            "optimizer": fit.optimizer.state_dict(),
            "epoch": epoch + 1,
            "best": best,
            "anchor": anchor,
            "stale": stale,
            "scaler": fit.scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "signature": signature,
            "selected": selected,
        }
        if fit.aux is not None:
            state.update(
                projection=fit.aux.state_dict(),
                memory=fit.memory.values,
                memory_valid=torch.from_numpy(fit.memory.valid.copy()),
            )
        save(last_file, state)
        if chosen or not best_file.is_file():
            save(best_file, selected)
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "epoch": epoch + 1,
                    "loss": loss,
                    "validation": score,
                    "saved_best": chosen,
                }
            ),
            flush=True,
        )
    selected = torch.load(best_file, map_location="cpu", weights_only=True)
    fit.model.load_state_dict(selected["model"], strict=True)
    print(f"Selected {args.stage} checkpoint at epoch {selected['epoch']}", flush=True)


if __name__ == "__main__":
    main()
