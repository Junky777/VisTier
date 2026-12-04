"""Whole-frame DINOv2 cosine similarity for validation of the frame ranker."""

from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from ..geometry import VIEWS
from ..weights import file_digest


# timm/vit_small_patch14_dinov2.lvd142m, model.safetensors at the pinned revision.
DINO_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
DINO_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"


class DINOReferenceScorer:
    """Load the external frozen ViT-S/14 locally and encode 224 x 224 RGB canvases."""

    def __init__(self, checkpoint, *, device="cpu", batch_size=8):
        from timm import create_model

        checkpoint = Path(checkpoint)
        if file_digest(checkpoint) != DINO_SHA256:
            raise ValueError(
                "Unexpected DINOv2 checkpoint. Use the documented timm model.safetensors revision."
            )
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda") or (
            self.device.type == "cuda" and not torch.cuda.is_available()
        ):
            raise ValueError("The requested DINOv2 device is unavailable")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        # timm's pretrained filter resamples the checkpoint's position embedding to the
        # 224-pixel input grid. A bare load_state_dict would skip that registered step.
        self.model = create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            img_size=224,
            pretrained_cfg_overlay={"file": str(checkpoint), "hf_hub_id": None},
        )
        self.model.to(self.device).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]

    @torch.inference_mode()
    def encode(self, images):
        rgb = np.asarray(images)
        if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3):
            raise ValueError("Expected letterboxed RGB uint8 images with shape [N,224,224,3]")
        if not len(rgb):
            raise ValueError("At least one image is required")
        embeddings = []
        for i in range(0, len(rgb), self.batch_size):
            batch = np.ascontiguousarray(rgb[i : i + self.batch_size])
            x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            context = (
                torch.autocast("cuda", dtype=torch.float16)
                if self.device.type == "cuda"
                else nullcontext()
            )
            with context:
                z = self.model((x - self.mean) / self.std)
            embeddings.append(normalize(z.float(), dim=-1).cpu().numpy())
        return np.concatenate(embeddings)


def reference_scores(
    candidate_images,
    reference_images,
    views,
    *,
    scorer=None,
    checkpoint=None,
    device="cpu",
    batch_size=8,
):
    """Cosine per candidate against the matching view's reference frame, in input order."""
    if scorer is None:
        if checkpoint is None:
            raise ValueError("Pass a DINOReferenceScorer or the external DINOv2 checkpoint")
        scorer = DINOReferenceScorer(checkpoint, device=device, batch_size=batch_size)
    if isinstance(reference_images, Mapping):
        ref = np.stack(
            [
                reference_images[v] if v in reference_images else reference_images[i]
                for i, v in enumerate(VIEWS)
            ]
        )
    else:
        ref = np.asarray(reference_images)
    if len(ref) != len(VIEWS) or len(candidate_images) != len(views):
        raise ValueError("Supply one reference per view and one view index per candidate")
    vi = np.asarray([VIEWS.index(v) if isinstance(v, str) else int(v) for v in views])
    if not len(vi):
        return np.empty(0, np.float32)
    if np.any(vi < 0) or np.any(vi >= len(VIEWS)):
        raise ValueError("View indices must be 0 through 4")
    known = scorer.encode(ref)
    observed = scorer.encode(candidate_images)
    return np.asarray([row @ known[v] for row, v in zip(observed, vi)], np.float32)
