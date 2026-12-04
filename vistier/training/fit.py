"""Stage-specific optimization and validation. All input tensors belong to the current sweep."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..models import FetalRegionHead, ParentRegionHead, LandmarkHead, LocalizationModel, FrameRanker
from .data import batches, interval_seconds, load_arrays, tensor
from .objectives import coverage_loss, map_loss, ranking_loss, temporal_loss, view_pairs, ViewMemory


def image_tensor(rgb, device):
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3):
        raise ValueError("Expected uint8 RGB canvases of shape [N,224,224,3]")
    x = tensor(rgb, device).permute(0, 3, 1, 2) / 255
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (x - mean) / std


def iou(a, b):
    start = np.maximum(a[: len(a) // 2], b[: len(b) // 2])
    end = np.minimum(a[len(a) // 2 :], b[len(b) // 2 :])
    inter = float(np.maximum(0, end - start).prod())
    areas = [(np.asarray(v[len(v) // 2 :]) - v[: len(v) // 2]).prod() for v in (a, b)]
    return inter / max(float(sum(areas)) - inter, 1e-12)


class Fit:
    def __init__(self, stage, config, rows, cache, device, mstcn_source=None, random_convnext=False):
        self.stage, self.cfg, self.cache, self.device = stage, config, cache, device
        self.training = [r for r in rows if r["split"] == "train"]
        self.validation = [r for r in rows if r["split"] == "validation"]
        if stage in {"parent", "landmark", "ranker"}:
            self.training.sort(key=lambda row: row["id"])
        if stage == "ranker":
            eligible = []
            for row in self.training:
                with np.load(cache / stage / (row["id"] + ".npz"), allow_pickle=False) as archive:
                    if len(archive["view"]):
                        eligible.append(row)
            self.training = eligible
        self.aux = None
        self.memory = None
        self.pairs = {}
        self.fetal_data = None
        if stage == "convnext":
            from timm import create_model

            self.model = create_model(
                "convnext_tiny.fb_in22k_ft_in1k", pretrained=not random_convnext, num_classes=6
            )
        elif stage == "locator":
            if not mstcn_source:
                raise ValueError("--mstcn-source is required for the temporal locator")
            self.model = LocalizationModel(mstcn_source)
            with torch.random.fork_rng(devices=[]):
                self.aux = nn.Sequential(
                    nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 128)
                ).to(device)
            self.memory = ViewMemory(self.training, device)
        elif stage == "ranker":
            self.model = FrameRanker(study_initialization=True)
        elif stage == "parent":
            # In the study the full six-class encoder was instantiated and restored
            # before initializing this head. Preserve the seeded draw order when
            # its features are supplied as a cache.
            from timm import create_model

            create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=6)
            self.model = ParentRegionHead()
        else:
            self.model = {"fetal": FetalRegionHead, "landmark": LandmarkHead}[stage]()
        self.model.to(device)
        if stage == "locator":
            groups = [
                {"params": self.model.temporal.parameters(), "lr": config["lr"]},
                {"params": self.model.spatial_adapter.parameters(), "lr": config["adapter_lr"]},
                {"params": self.aux.parameters(), "lr": config["adapter_lr"]},
            ]
            self.optimizer = torch.optim.Adam(groups, weight_decay=config["weight_decay"])
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
            )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=stage == "convnext" and device.type == "cuda"
        )

    def read(self, row):
        return load_arrays(self.cache, self.stage, row)

    def update(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        parameters = list(self.model.parameters())
        if self.aux is not None:
            parameters += list(self.aux.parameters())
        nn.utils.clip_grad_norm_(parameters, self.cfg["clip"], error_if_nonfinite=True)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return float(loss.detach())

    def _convnext(self, group, epoch):
        i = group[0]
        data = self.read(self.training[i])
        y = data["labels"]
        rng = np.random.default_rng(self.cfg["seed"] + epoch * 10000 + int(i))
        picks = []
        for label in range(6):
            members = np.flatnonzero(y == label)
            if len(members):
                picks.extend(rng.choice(members, min(4, len(members)), replace=False))
        images = np.concatenate((data["rgb"][picks], data["reference_rgb"]))
        targets = np.concatenate((y[picks], np.arange(5)))
        with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
            logits = self.model(image_tensor(images, self.device))
            return F.cross_entropy(logits, tensor(targets, self.device, torch.long))

    def _spatial(self, group):
        records = [self.read(self.training[i]) for i in group]

        def joined(key, dtype=torch.float32):
            return tensor(np.concatenate([r[key] for r in records]), self.device, dtype)

        if self.stage == "parent":
            pred = self.model(joined("fine"), joined("coarse"))
        else:
            pred = self.model(joined("tokens"))
        landmark = self.stage == "landmark"
        return map_loss(
            pred,
            joined("target"),
            joined("valid", torch.bool),
            equal_images=landmark,
            smooth=1e-6 if landmark else 1.0,
        )

    def _locator(self, index, epoch):
        row = self.training[index]
        data = self.read(row)
        labels = tensor(data["labels"], self.device, torch.long)
        g = tensor(data["global_features"], self.device)
        adapter = self.model.spatial_adapter
        desc, _ = adapter.read(tensor(data["tokens"], self.device))
        fused = g + adapter.residual(torch.cat((adapter.global_norm(g), desc), dim=-1))
        stages = self.model.temporal(fused.T[None])
        _, ref_weights = adapter.read(tensor(data["ref_tokens"], self.device))
        ac = coverage_loss(
            ref_weights,
            tensor(data["ac_target"], self.device),
            tensor(data["ac_valid"], self.device, torch.bool),
        )
        z = F.normalize(self.aux(desc), dim=-1)
        if index not in self.pairs:
            self.pairs[index] = view_pairs(row["id"], data["labels"])
        vc = self.memory.loss(z, self.pairs[index], index, self.cfg["seed"], epoch)
        loss = temporal_loss(stages, labels) + min(1, (epoch + 1) / 5) * (0.1 * ac + 0.05 * vc)
        value = self.update(loss)
        self.memory.update(z.detach(), labels, index)
        return value

    def _scores(self, data, chunk_size=256):
        features = ("global_features", "parent_mean", "landmark_cells", "peak_probs", "parent_valid")
        values = []
        for begin in range(0, len(data["view"]), chunk_size):
            sl = slice(begin, begin + chunk_size)
            inputs = [tensor(data[k][sl], self.device) for k in features]
            values.append(self.model(*inputs, tensor(data["view"][sl], self.device, torch.long)))
        return torch.cat(values) if values else torch.empty(0, device=self.device)

    def _ranker(self, group):
        records = []
        for i in group:
            row = self.training[i]
            data = self.read(row)
            if len(data["view"]):
                expected = np.asarray(row["reference"])[data["view"]]
                if not np.array_equal(data["observed"].astype(bool), data["frame"] == expected):
                    raise ValueError("Ranker positive does not match the original reference frame")
                records.append(data)
        if not records:
            return None
        keys = (
            "global_features",
            "parent_mean",
            "landmark_cells",
            "peak_probs",
            "parent_valid",
            "view",
        )
        joined = {k: np.concatenate([r[k] for r in records]) for k in keys}
        scores = self._scores(joined, chunk_size=len(joined["view"]))
        losses = []
        for data, case_scores in zip(
            records, scores.split([len(r["view"]) for r in records]), strict=True
        ):
            views = tensor(data["view"], self.device, torch.long)
            observed = tensor(data["observed"], self.device, torch.bool)
            losses.append(ranking_loss(case_scores, views, observed))
        return torch.stack(losses).mean()

    def train_epoch(self, epoch):
        self.model.train()
        rng = np.random.default_rng(self.cfg["seed"] + epoch)
        losses = []
        if self.stage == "fetal":
            if self.fetal_data is None:
                rows = [self.read(r) for r in self.training]
                self.fetal_data = {
                    k: np.concatenate([r[k] for r in rows]) for k in ("tokens", "target")
                }
            bank = self.fetal_data
            for indices in batches(rng.permutation(len(bank["target"])), self.cfg["batch"]):
                pred = self.model(tensor(bank["tokens"][indices], self.device))
                losses.append(self.update(map_loss(pred, tensor(bank["target"][indices], self.device))))
        else:
            for group in batches(rng.permutation(len(self.training)), self.cfg["batch"]):
                if self.stage == "locator":
                    losses.append(self._locator(int(group[0]), epoch))
                    continue
                if self.stage == "convnext":
                    loss = self._convnext(group, epoch)
                elif self.stage == "ranker":
                    loss = self._ranker(group)
                else:
                    loss = self._spatial(group)
                if loss is not None:
                    losses.append(self.update(loss))
        if not losses:
            raise ValueError("No labeled observations contributed to this epoch")
        return float(np.mean(losses))

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        scores = []
        confusion = np.zeros((6, 6), int)
        if self.stage in {"parent", "landmark"}:
            return None
        for row in self.validation:
            data = self.read(row)
            if self.stage == "convnext":
                for start in range(0, len(data["labels"]), 32):
                    sl = slice(start, start + 32)
                    with torch.autocast(
                        device_type=self.device.type, enabled=self.device.type == "cuda"
                    ):
                        predicted = self.model(image_tensor(data["rgb"][sl], self.device)).argmax(-1)
                    np.add.at(confusion, (data["labels"][sl], predicted.cpu().numpy()), 1)
            elif self.stage == "fetal":
                from ..geometry import fetal_crop_box

                probs = self.model(tensor(data["tokens"], self.device)).sigmoid().cpu().numpy()
                sizes = np.broadcast_to(data["image_hw"], (len(probs), 2))
                for prob, truth, (h, w) in zip(probs, data["boxes"], sizes.tolist(), strict=True):
                    scale = 224 / max(h, w)
                    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                    canvas = ((224 - nw) // 2, (224 - nh) // 2, nw, nh)
                    box, _ = fetal_crop_box(prob, canvas, w, h)
                    scores.append(iou(np.array(box) / [w, h, w, h], truth))
            elif self.stage == "locator":
                from ..geometry import ordered_intervals

                logits, _ = self.model(
                    tensor(data["global_features"], self.device), tensor(data["tokens"], self.device)
                )
                probs = logits[-1, 0].softmax(0).T.cpu().numpy()
                fps, duration = row["fps"], row["frame_count"] / row["fps"]
                predicted = ordered_intervals(probs, data["frames"], fps, duration)
                for item, truth in zip(predicted, interval_seconds(row), strict=True):
                    scores.append(iou([item["start_s"], item["end_s"]], truth))
            else:
                if np.asarray(data["observed"]).any() or not np.isfinite(data["dino"]).all():
                    raise ValueError(
                        "Validation positives are forbidden and DINO scores must be finite"
                    )
                if set(data["view"]) != set(range(5)):
                    raise ValueError("Validation requires five nonempty candidate bags")
                values = self._scores(data).cpu().numpy()
                for view in range(5):
                    ix = np.flatnonzero(data["view"] == view)
                    if not np.all(np.diff(data["frame"][ix]) > 0):
                        raise ValueError("Candidates must be sorted by original frame within each view")
                    scores.append(float(data["dino"][ix[np.argmax(values[ix])]]))
        if self.stage == "convnext":
            return float(
                np.mean(2 * confusion.diagonal() / np.maximum(1, confusion.sum(0) + confusion.sum(1)))
            )
        return float(np.mean(scores))
