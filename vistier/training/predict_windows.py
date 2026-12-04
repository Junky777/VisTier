"""Export native-frame intervals from one user-trained VisTier locator checkpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..geometry import ordered_intervals, sampling_grid
from ..models import LocalizationModel
from .data import load_cases, tensor


def select_held_out(master, fit, plan, fold):
    train_patients = {r["patient"] for r in master if r["split"] == "train"}
    expected_validation = {r["patient"] for r in master if r["split"] == "validation"}
    master_by_id = {r["id"]: r for r in master}
    for row in fit:
        original = master_by_id.get(row["id"])
        if original is None or original["patient"] != row["patient"]:
            raise ValueError("Fit manifest includes a case/patient outside the master manifest")
    fitted = {r["patient"] for r in fit if r["split"] == "train"}
    tuned = {r["patient"] for r in fit if r["split"] == "validation"}
    if fold == "validation":
        entry = plan["validation"]
        if (
            fitted != train_patients
            or set(entry["fit_patients"]) != fitted
            or not tuned <= expected_validation
        ):
            raise ValueError("Validation-model fit/tuning patients do not match the master split")
        rows = [r for r in master if r["split"] == "validation"]
    else:
        entry = plan["folds"][fold]
        allowed, held = set(entry["fit_patients"]), set(entry["held_out_patients"])
        if not held or allowed & held or allowed | held != train_patients or fitted | tuned != allowed:
            raise ValueError(
                "Fold-training and checkpoint-selection patients must exclude all held-out patients"
            )
        rows = [r for r in master if r["split"] == "train" and r["patient"] in held]
    if not rows:
        raise ValueError("No held-out sweeps to predict")
    return entry, rows


@torch.inference_mode()
def export(args):
    master, fit = load_cases(args.manifest), load_cases(args.fit_manifest)
    plan = json.loads(args.folds.read_text(encoding="utf-8"))
    entry, held = select_held_out(master, fit, plan, args.fold)
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    model_id = args.model_id or digest
    if entry.get("model_id") not in {"", model_id}:
        raise ValueError("The requested model ID does not match the fold plan")
    expected_hash = entry.get("checkpoint_sha256")
    if expected_hash and digest != expected_hash:
        raise ValueError("Checkpoint SHA-256 does not match the fold plan")
    manifest_hash = hashlib.sha256(args.fit_manifest.read_bytes()).hexdigest()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("stage") != "locator" or state.get("training_manifest_sha256") != manifest_hash:
        raise ValueError("Supply training's best.pt and the exact manifest used for this locator fit")
    device = torch.device(args.device)
    model = LocalizationModel(args.mstcn_source).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    output = []
    for row in held:
        with np.load(args.cache / "locator" / (row["id"] + ".npz"), allow_pickle=False) as arrays:
            frames = arrays["frames"]
            if not np.array_equal(frames, sampling_grid(row["frame_count"], row["fps"])):
                raise ValueError("Locator feature cache has a different source frame grid")
            logits, _ = model(
                tensor(arrays["global_features"], device), tensor(arrays["tokens"], device)
            )
        probs = logits[-1, 0].softmax(0).T.cpu().numpy()
        bounds = ordered_intervals(probs, frames, row["fps"], row["frame_count"] / row["fps"])
        for view, win in enumerate(bounds):
            output.append(
                {
                    "id": row["id"],
                    "view": view,
                    "fold": args.fold,
                    "model_id": model_id,
                    "start_frame": win["start_frame"],
                    "end_frame": win["end_frame"],
                    "start_s": win["start_s"],
                    "end_s": win["end_s"],
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Exported {len(output)} intervals; model_id={model_id}, checkpoint_sha256={digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "fit-manifest", "folds", "cache", "checkpoint", "mstcn-source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fold", choices=["0", "1", "2", "3", "4", "validation"], required=True)
    parser.add_argument("--model-id", help="Defaults to the checkpoint SHA-256")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    export(parser.parse_args())
