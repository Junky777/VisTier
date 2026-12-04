"""Trainable VisTier components and interfaces for the frozen visual encoders."""

from hashlib import sha256
from pathlib import Path
from types import ModuleType

import torch
from torch import nn
import torch.nn.functional as F


MSTCN_COMMIT = "9d31fb3c23467b9ce3030d43b6d33a96869b6422"
MSTCN_SHA256 = "90d1aa702321e323602d75695b4460cdd3014faade5d2ee62bb0ec2303b2e61d"


def temporal_model(source):
    """Load the authors' MS-TCN++ module from their pinned, separately obtained release."""
    path = Path(source)
    if path.is_dir():
        path = path / "model.py"
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != MSTCN_SHA256:
        raise ValueError(f"MS-TCN++ model.py does not match sj-li/MS-TCN2 at {MSTCN_COMMIT}.")
    module = ModuleType("vistier_upstream_mstcn2")
    module.__file__ = str(path)
    # Execute exactly the bytes that were checked, including on filesystems where a
    # second read could race a replacement of the upstream file.
    exec(compile(content, str(path), "exec"), module.__dict__)
    return module.MS_TCN2(11, 10, 3, 64, 768, 6)


class FetalRegionHead(nn.Module):
    """Predict one 16 x 16 fetal-region logit map from full-frame patch tokens."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU())
        self.spatial = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 1, 1)
        )

    def forward(self, tokens):
        grid = self.projection(tokens).transpose(1, 2).reshape(-1, 64, 16, 16)
        return self.spatial(grid)[:, 0]


class ParentEncoder(nn.Module):
    """The three ConvNeXt-Tiny stages used by the parent-region predictor."""

    def __init__(self):
        super().__init__()
        from timm import create_model

        network = create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=6)
        self.stem = network.stem
        self.stages = network.stages[:3]

    def forward(self, images):
        x = self.stages[0](self.stem(images))
        fine = self.stages[1](x)
        return fine, self.stages[2](fine)


class ParentRegionHead(nn.Module):
    """Predict all 15 regional logits on a 28 x 28 grid."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Conv2d(192, 64, 1)
        self.coarse = nn.Conv2d(384, 64, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(130, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Conv2d(64, 15, 1)
        axis = torch.linspace(-1, 1, 28)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coords", torch.stack((x, y)).unsqueeze(0))

    def forward(self, fine, coarse):
        coarse_grid = F.interpolate(
            self.coarse(coarse), size=(28, 28), mode="bilinear", align_corners=False
        )
        joined = torch.cat(
            (self.fine(fine), coarse_grid, self.coords.expand(len(fine), -1, -1, -1)), dim=1
        )
        return self.head(self.fuse(joined))


class LandmarkHead(nn.Module):
    """Predict structure logits from patches on one automatic parent crop."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU(), nn.Linear(64, 15))

    def forward(self, tokens):
        return self.net(tokens).transpose(1, 2).reshape(-1, 15, 16, 16)


class SpatialAdapter(nn.Module):
    """Cross-tier focusing on a fetal crop and residual fusion with the full frame."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU())
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(64, 128, 3, dilation=d, padding=d), nn.GroupNorm(8, 128), nn.GELU()
                )
                for d in (1, 2)
            ]
        )
        self.fuse = nn.Sequential(nn.Conv2d(256, 128, 1), nn.GroupNorm(8, 128), nn.GELU())
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(128, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 128, 1),
            nn.Sigmoid(),
        )
        self.attention = nn.Conv2d(128, 1, 1)
        self.global_norm = nn.LayerNorm(768)
        self.residual = nn.Sequential(
            nn.Linear(1024, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 768)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def read(self, tokens):
        x = self.project(tokens).transpose(1, 2).reshape(-1, 64, 16, 16)
        h = self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))
        h = h * self.se(h)
        attention = self.attention(h).flatten(1).softmax(dim=-1)
        uniform = h.mean(dim=(-1, -2))
        focused = (h.flatten(2) * attention[:, None]).sum(dim=-1)
        return torch.cat((uniform, focused), dim=-1), attention

    def forward(self, global_features, tokens):
        descriptor, attention = self.read(tokens)
        residual = self.residual(torch.cat((self.global_norm(global_features), descriptor), dim=-1))
        return global_features + residual, attention


class LocalizationModel(nn.Module):
    """Map one sweep to multi-stage logits [4, 1, 6, T] and attention [T, 256]."""

    def __init__(self, mstcn_source):
        super().__init__()
        self.temporal = temporal_model(mstcn_source)
        self.spatial_adapter = SpatialAdapter()

    def forward(self, global_features, fetal_tokens):
        fused, attention = self.spatial_adapter(global_features, fetal_tokens)
        return self.temporal(fused.T.unsqueeze(0)), attention


class SelfGatedBlock(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(3 * width, 32), nn.GELU(), nn.Linear(32, 1))
        self.self_value = nn.Linear(width, width)
        self.message = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        gate = self.edge(torch.cat((x, x, x * x), dim=-1)).sigmoid()
        return x + F.gelu(self.norm(self.self_value(x) + gate * self.message(x)))


class FrameRanker(nn.Module):
    """Score candidate frames using their full image, parent region and landmark quadrants."""

    def __init__(self, *, study_initialization=False):
        super().__init__()
        self.global_project = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU())
        self.parent_project = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 32), nn.GELU())
        if study_initialization:
            # The original initialization built a baseline head before keeping its
            # global and parent projections. Match its random draws for seed replay.
            for inputs, outputs in ((1024, 32), (201, 128), (128, 1)):
                nn.Linear(inputs, outputs)
        self.patch = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 128), nn.GELU())
        self.parent_condition = nn.Linear(32, 128)
        self.view_embed = nn.Embedding(5, 128)
        self.structure_embed = nn.Embedding(8, 128)
        self.position_embed = nn.Parameter(torch.randn(4, 128) * 0.02)
        self.initial_norm = nn.LayerNorm(128)
        self.within = nn.ModuleList([SelfGatedBlock(), SelfGatedBlock()])
        self.between = SelfGatedBlock()
        self.pick = nn.Sequential(
            nn.Linear(489, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )
        self.register_buffer(
            "structure_ids", torch.tensor([[0, 1, 2], [3, 7, 7], [4, 7, 7], [5, 7, 7], [6, 7, 7]])
        )

    def forward(
        self, global_features, parent_mean, landmark_cells, peak_probs, parent_valid, view_index
    ):
        parent = self.parent_project(parent_mean)
        structures = self.structure_ids[view_index]
        valid = (structures != 7)[..., None]
        x = self.patch(landmark_cells) + self.parent_condition(parent)[:, None, None]
        x = (
            x
            + self.view_embed(view_index)[:, None, None]
            + self.structure_embed(structures)[:, :, None]
        )
        x = self.initial_norm(x + self.position_embed[None, None]).reshape(-1, 4, 128)
        for block in self.within:
            x = block(x)
        pooled = x.mean(1).reshape(-1, 3, 128) * valid
        descriptors = self.between(pooled) * valid
        view_code = F.one_hot(view_index, num_classes=5).to(parent.dtype)
        readout = torch.cat(
            (
                self.global_project(global_features),
                parent,
                descriptors.flatten(1),
                peak_probs,
                parent_valid.reshape(-1, 1).to(parent.dtype),
                view_code,
            ),
            dim=1,
        )
        return self.pick(readout).squeeze(-1)
