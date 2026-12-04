"""Losses for the annotated visual maps, temporal stages and frame ranking."""

import hashlib

import numpy as np
import torch
from torch.nn import functional as F


def map_loss(logits, target, valid=None, equal_images=False, smooth=1.0):
    """Unweighted BCE plus soft Dice. Missing annotations contribute no loss."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((-1, -2))
    probability = logits.sigmoid()
    intersection = (probability * target).sum((-1, -2))
    dice = 1 - (2 * intersection + smooth) / (probability.sum((-1, -2)) + target.sum((-1, -2)) + smooth)
    per_map = bce + dice
    if valid is None:
        return per_map.mean()
    if not valid.any():
        return None
    if equal_images:
        per_image = (per_map * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        return per_image[valid.any(-1)].mean()
    return per_map[valid].mean()


def temporal_loss(stages, labels):
    loss = stages.new_zeros(())
    for logits in stages:
        loss = loss + F.cross_entropy(logits, labels[None])
        if logits.shape[-1] > 1:
            logp = F.log_softmax(logits, dim=1)
            delta = logp[:, :, 1:] - logp[:, :, :-1].detach()
            loss = loss + 0.15 * delta.square().clamp(max=16).mean()
    return loss


def coverage_loss(attention, target, valid):
    if not valid.any():
        return attention.sum() * 0
    mass = (attention[:, None, :] * target.flatten(2)).sum(-1).clamp_min(1e-7)
    per_image = (-mass.log() * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return per_image[valid.any(-1)].mean()


def view_pairs(case, labels):
    """Fix the within-sweep pairs independently of the epoch and optimizer seed."""
    digest = hashlib.sha256(case.encode("utf-8")).hexdigest()
    rng = np.random.default_rng(int(digest[:8], 16) + 20261018)
    pairs = []
    for view in range(5):
        members = np.flatnonzero(labels == view)
        if len(members) < 2:
            continue
        anchors = members[
            np.unique(np.rint(np.linspace(0, len(members) - 1, min(4, len(members)))).astype(int))
        ]
        others = np.flatnonzero((labels != view) & (labels < 5))
        adjacent = np.count_nonzero((labels < 5) & (np.abs(labels.astype(int) - view) == 1))
        n_neg = min(4, adjacent or len(others))
        for anchor in anchors:
            positive = int(rng.choice(members[members != anchor]))
            negatives = rng.choice(others, n_neg, replace=False).tolist()
            pairs.append((view, int(anchor), positive, negatives))
    return pairs


class ViewMemory:
    """Training-only EMA of sweep/view embeddings. Not included in export weights."""

    def __init__(self, rows, device):
        self.patients = [r["patient"] for r in rows]
        self.values = torch.zeros(len(rows), 5, 128, device=device)
        self.valid = np.zeros((len(rows), 5), bool)

    def loss(self, embedding, pairs, index, seed, epoch):
        rng = np.random.default_rng(seed + 1009 * epoch + index)
        eligible = np.array([p != self.patients[index] for p in self.patients])
        by_view = {}
        for view, anchor, positive, negatives in pairs:
            pos = [embedding[positive]]
            neg = [embedding[n] for n in negatives]
            for label in [view] + [j for j in range(5) if j != view]:
                choices = np.flatnonzero(self.valid[:, label] & eligible)
                if len(choices):
                    vec = self.values[int(rng.choice(choices)), label].detach()
                    (pos if label == view else neg).append(vec)
            if neg:
                scores = torch.stack(pos + neg) @ embedding[anchor] / 0.1
                by_view.setdefault(view, []).append(
                    torch.logsumexp(scores, 0) - scores[: len(pos)].mean()
                )
        if not by_view:
            return embedding.sum() * 0
        return torch.stack([torch.stack(values).mean() for values in by_view.values()]).mean()

    @torch.no_grad()
    def update(self, embedding, labels, index):
        for view in range(5):
            selected = labels == view
            if not selected.any():
                continue
            value = F.normalize(embedding[selected].mean(0), dim=0)
            if self.valid[index, view]:
                value = F.normalize(0.9 * self.values[index, view] + 0.1 * value, dim=0)
            self.values[index, view] = value
            self.valid[index, view] = True


def ranking_loss(scores, views, observed):
    """One positive per retained bag. Average views per sweep before averaging sweeps."""
    terms = []
    for view in views.unique():
        selected = views == view
        positive = observed[selected].nonzero(as_tuple=True)[0]
        if len(positive) != 1:
            raise ValueError(
                "A training candidate bag must contain exactly one original reference frame"
            )
        terms.append(F.cross_entropy((scores[selected].sigmoid() / 0.1)[None], positive))
    return torch.stack(terms).mean() if terms else None
