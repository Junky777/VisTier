"""Convert six user-supplied checkpoints into an inference-only safetensors directory."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vistier.weights import ROLES, file_digest, new_component


def extract(role, checkpoint, model):
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    values = raw.get("model", raw.get("head", raw))
    selected = {}
    for key, template in model.state_dict().items():
        source = key
        if role == "locator" and key not in values:
            if key.startswith("spatial_adapter."):
                source = "adapter." + key.removeprefix("spatial_adapter.")
            elif key.startswith("temporal."):
                source = "base." + key.removeprefix("temporal.")
        value = values.get(source)
        if not isinstance(value, torch.Tensor) or value.shape != template.shape:
            raise ValueError(f"{role}: checkpoint is missing the expected tensor {key}")
        if value.dtype != template.dtype:
            raise ValueError(f"{role}: dtype mismatch for {key}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"{role}: non-finite model tensor {key}")
        # Only inference module state is eligible. Optimizer, RNG, path strings, training
        # memory and generic objects from a training checkpoint never enter the result.
        selected[key] = value.detach().cpu().contiguous().clone()
    model.load_state_dict(selected, strict=True)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for the inference-only bundle"
    )
    parser.add_argument(
        "--mstcn-source", type=Path, required=True, help="Pinned upstream MS-TCN2 checkout or model.py"
    )
    for role in ROLES:
        parser.add_argument("--" + role.replace("_", "-"), dest=role, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        hashes = {}
        for role in ROLES:
            model = new_component(role, args.mstcn_source)
            tensors = extract(role, getattr(args, role), model)
            path = staged / f"{role}.safetensors"
            save_file(tensors, str(path))
            hashes[path.name] = file_digest(path)
        (staged / "manifest.json").write_text(
            json.dumps({"format": "vistier-inference-v1", "files": hashes}, sort_keys=True, indent=2)
            + "\n",
            encoding="utf8",
        )
        staged.rename(output)
    print(f"Wrote {len(hashes)} inference-only tensor files to {output}")


if __name__ == "__main__":
    main()
