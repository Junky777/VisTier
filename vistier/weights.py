"""Offline, checksum-verified loading of inference-only tensor files."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .models import (
    FrameRanker,
    LocalizationModel,
    FetalRegionHead,
    ParentEncoder,
    ParentRegionHead,
    LandmarkHead,
)


FETALCLIP_SHA256 = "90916caa408baf9374ee3f8c1533463331a4ace37a13e61385e782905b35c310"
ROLES = ("locator", "ranker", "fetal_region", "parent_encoder", "parent_region", "landmark")


def file_digest(path):
    with Path(path).open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def new_component(role, mstcn_source=None):
    if role == "locator":
        return LocalizationModel(mstcn_source)
    return {
        "ranker": FrameRanker,
        "fetal_region": FetalRegionHead,
        "parent_encoder": ParentEncoder,
        "parent_region": ParentRegionHead,
        "landmark": LandmarkHead,
    }[role]()


class FetalCLIP(nn.Module):
    """Visual tower from the authors' unmodified external FetalCLIP weight file."""

    def __init__(self, weight):
        super().__init__()
        from open_clip.model import _build_vision_tower

        weight = Path(weight)
        if file_digest(weight) != FETALCLIP_SHA256:
            raise ValueError("FetalCLIP checksum mismatch. Obtain the original FetalCLIP_weights.pt.")
        cfg = dict(image_size=224, layers=24, width=1024, patch_size=14)
        with torch.device("meta"):
            self.tower = _build_vision_tower(768, cfg)
        bundle = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
        state = bundle.get("state_dict", bundle)
        visual = {
            key.removeprefix("module.").removeprefix("visual."): value
            for key, value in state.items()
            if key.removeprefix("module.").startswith("visual.")
        }
        self.tower.load_state_dict(visual, strict=True, assign=True)
        self.tower.float().eval().requires_grad_(False)
        self.tower.transformer.resblocks[-1].register_forward_hook(self._capture)
        self._patches = None
        self.register_buffer(
            "mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None],
            persistent=False,
        )

    def _capture(self, module, inputs, output):
        self._patches = output

    def forward(self, rgb):
        """Return global [N,768] and spatial [N,256,1024] features from NHWC uint8 inputs."""
        x = rgb.permute(0, 3, 1, 2).to(self.mean.device, torch.float32) / 255.0
        global_features = self.tower((x - self.mean) / self.std)
        patches = self._patches
        self._patches = None
        if not self.tower.transformer.batch_first:
            patches = patches.transpose(0, 1)
        return global_features.float(), patches[:, 1:].float()


def load_components(folder, mstcn_source, device):
    """The manifest permits only the six named files and never provides executable modules."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    expected = {f"{role}.safetensors" for role in ROLES}
    if manifest.get("format") != "vistier-inference-v1" or set(manifest.get("files", {})) != expected:
        raise ValueError("Expected the six inference tensors listed by a VisTier v1 manifest.")
    modules = {}
    for role in ROLES:
        name = f"{role}.safetensors"
        path = folder / name
        if file_digest(path) != manifest["files"][name]:
            raise ValueError(f"Checksum mismatch for {name}")
        model = new_component(role, mstcn_source)
        model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        modules[role] = model.to(device).eval().requires_grad_(False)
    return modules
