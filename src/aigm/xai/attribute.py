"""E6 steps 3 and 6: attribution maps and the deletion test, for one model and its cases.

All methods work on the backbone's input: the 224 x 224 standardised log-mel image the frontend
makes from the waveform (rows: mel bands from 20 Hz to 7 kHz, low to high; columns: 10 s). The
target is the detection score, logit(generated) - logit(real), so positive attribution is
evidence for "generated". The occlusion and deletion baseline is 0, the clip's mean after
standardisation; a silent clip also maps to 0, so it is the "silence" baseline of IG too.
Forward-only passes (occlusion, deletion) may run in mixed precision, as the evaluation does;
gradients (Grad-CAM, IG) are computed in float32.

Methods (names used in every output):
  gradcam        Grad-CAM on the last convolutional block, upsampled bilinearly
  ig_silence     Integrated Gradients from silence (all zeros)
  ig_mean        Integrated Gradients from the mean input over the model's training clips
  occ_patch      occlusion with half-overlapping time-frequency patches
  occ_band       occlusion of one band of rows over all time
  occ_segment    occlusion of one segment of columns over all frequencies
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, LayerAttribution, LayerGradCam
from torch import nn

from aigm.models import Detector, detection_score

METHODS = ("gradcam", "ig_silence", "ig_mean", "occ_patch", "occ_band", "occ_segment")


class ScoreHead(nn.Module):
    """Backbone input -> detection score per clip."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return detection_score(self.backbone(x))


def last_conv_block(backbone: nn.Module) -> nn.Module:
    if hasattr(backbone, "layer4"):  # ResNet18
        return backbone.layer4
    return backbone.features[-1]  # MobileNetV2: last conv block; small CNN: its last stage


def spans(size: int, window: int, stride: int) -> list[tuple[int, int]]:
    """Windows of `window` every `stride`, the last one flush with the end."""
    starts = list(range(0, max(size - window, 0) + 1, stride))
    if starts[-1] + window < size:
        starts.append(size - window)
    return [(s, s + window) for s in starts]


def even_spans(size: int, parts: int) -> list[tuple[int, int]]:
    edges = [round(i * size / parts) for i in range(parts + 1)]
    return list(zip(edges[:-1], edges[1:], strict=True))


def occlusion_masks(size: int, patch, stride, band_rows: int,
                    segments: int) -> dict[str, list[tuple[int, int, int, int]]]:  # fmt: skip
    """(row0, row1, col0, col1) per occlusion, by method."""
    rows, cols = spans(size, patch[0], stride[0]), spans(size, patch[1], stride[1])
    return {
        "occ_patch": [(r0, r1, c0, c1) for r0, r1 in rows for c0, c1 in cols],
        "occ_band": [(r0, r1, 0, size) for r0, r1 in spans(size, band_rows, band_rows)],
        "occ_segment": [(0, size, c0, c1) for c0, c1 in even_spans(size, segments)],
    }


def forward(head: nn.Module, x: torch.Tensor, amp: bool) -> torch.Tensor:
    with torch.autocast(x.device.type, enabled=amp and x.device.type == "cuda"):
        return head(x).float()


@torch.no_grad()
def occlusion(head: nn.Module, x: torch.Tensor, masks, batch_size: int,
              amp: bool = False) -> torch.Tensor:  # fmt: skip
    """Per pixel: mean over the occlusions covering it of score(x) - score(x occluded).

    Every (clip, occlusion) pair is one input; pairs are batched across clips and occlusions.
    """
    hole = torch.zeros(len(masks), 1, *x.shape[-2:], device=x.device)
    for j, (r0, r1, c0, c1) in enumerate(masks):
        hole[j, :, r0:r1, c0:c1] = 1
    base = forward(head, x, amp)
    total = torch.zeros_like(x)
    pairs = len(x) * len(masks)
    for start in range(0, pairs, batch_size):
        idx = torch.arange(start, min(start + batch_size, pairs), device=x.device)
        clip, mask = idx // len(masks), idx % len(masks)
        drop = base[clip] - forward(head, x[clip] * (1 - hole[mask]), amp)
        total.index_add_(0, clip, drop.view(-1, 1, 1, 1) * hole[mask])
    return total / hole.sum(0).clamp_min(1)


def integrated_gradients(head: nn.Module, x: torch.Tensor, baseline: torch.Tensor, steps: int,
                         max_steps: int, tolerance: float, batch_size: int,
                         ) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:  # fmt: skip
    """IG with the step count doubled per clip while |completeness error| / |score difference|
    exceeds `tolerance`. Returns maps, steps used and the final relative error per clip."""
    ig = IntegratedGradients(head)
    base = baseline.expand_as(x).contiguous()
    with torch.no_grad():
        gap = (head(x) - head(base)).abs().clamp_min(1e-6)
    maps = torch.zeros_like(x)
    used = np.zeros(len(x), dtype=int)
    error = np.full(len(x), np.inf)
    todo = torch.arange(len(x))
    n = steps
    while len(todo):
        attr, delta = ig.attribute(x[todo], baselines=base[todo], n_steps=n,
                                   internal_batch_size=batch_size,
                                   return_convergence_delta=True)  # fmt: skip
        rel = (delta.abs() / gap[todo]).detach().cpu().numpy()
        maps[todo] = attr.detach()
        used[todo.numpy()], error[todo.numpy()] = n, rel
        if n * 2 > max_steps:
            break
        todo = todo[torch.from_numpy(rel > tolerance)]
        n *= 2
    return maps, used, error


def gradcam(head: nn.Module, x: torch.Tensor, layer: nn.Module) -> torch.Tensor:
    cam = LayerGradCam(head, layer).attribute(x, relu_attributions=True)
    return LayerAttribution.interpolate(cam, tuple(x.shape[-2:]), "bilinear").detach()


@torch.no_grad()
def deletion_curves(head: nn.Module, x: torch.Tensor, maps: torch.Tensor, fractions,
                    block: int = 16, orders: torch.Tensor | None = None, batch_size: int = 256,
                    amp: bool = False) -> np.ndarray:  # fmt: skip
    """Score drop after setting the top `fractions` of `block` x `block` regions to 0.

    Regions are ranked by their mean signed attribution (most evidence for "generated" first);
    with `orders` (a permutation of the region indices per clip) the ranking is given instead
    (random deletion). Regions rather than pixels: scattered zero pixels are a texture the model
    never saw, which makes random deletion look effective and penalises coarse maps.
    """
    size = x.shape[-1]
    if size % block or x.shape[-2] != size:
        raise ValueError(f"block {block} does not tile a {size} x {size} input")
    n = size // block
    if orders is None:
        orders = torch.argsort(-F.avg_pool2d(maps, block).flatten(1), dim=1, stable=True)
    counts = [int(round(f * n * n)) for f in fractions]
    keep = torch.ones(len(x), len(counts), n * n, device=x.device)
    for j, k in enumerate(counts):
        keep[:, j].scatter_(1, orders[:, :k], 0)
    keep = F.interpolate(keep.view(-1, 1, n, n), scale_factor=block, mode="nearest")
    base = forward(head, x, amp)
    scores = torch.empty(len(keep), device=x.device)
    for start in range(0, len(keep), batch_size):
        part = slice(start, start + batch_size)
        clip = torch.arange(len(keep), device=x.device)[part] // len(counts)
        scores[part] = forward(head, x[clip] * keep[part], amp)
    return (base.repeat_interleave(len(counts)) - scores).view(len(x), -1).cpu().numpy()


def normalised(maps: torch.Tensor) -> torch.Tensor:
    """|map| scaled to sum 1 per clip (a map of zeros stays zero)."""
    a = maps.abs().flatten(1)
    return (a / a.sum(1, keepdim=True).clamp_min(1e-12)).view_as(maps)


def entropy(p: torch.Tensor) -> np.ndarray:
    """Shannon entropy of normalised maps, divided by its maximum (1 = spread evenly)."""
    flat = p.flatten(1).double()
    h = -(flat * torch.log(flat.clamp_min(1e-30))).sum(1)
    return (h / np.log(flat.shape[1])).cpu().numpy()


@dataclass
class Settings:
    batch_size: int = 32          # clips per step, and the gradient batch of IG
    forward_batch: int = 256      # inputs per forward pass of occlusion and deletion
    amp: bool = True              # mixed precision for those forward passes (CUDA only)
    deletion_block: int = 16
    ig_steps: int = 64
    ig_max_steps: int = 256
    ig_tolerance: float = 0.05
    patch: tuple[int, int] = (28, 23)
    patch_stride: tuple[int, int] = (14, 11)
    band_rows: int = 7
    segments: int = 10
    deletion_fractions: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                                             0.5)  # fmt: skip
    random_orders: int = 3
    seed: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class Result:
    """Per case and method: row and column profiles of the normalised |map|, deletion curves."""

    table: pd.DataFrame
    rows: np.ndarray  # [cases, methods, size]
    cols: np.ndarray  # [cases, methods, size]
    deletion: np.ndarray  # [cases, methods + 1 (random), fractions]
    mean_maps: dict[str, np.ndarray]
    map_counts: dict[str, int]
    examples: dict[str, np.ndarray]
    seconds: float


def attribute_cases(model: Detector, cases: pd.DataFrame, waves: np.ndarray,
                    mean_input: torch.Tensor, settings: Settings, device: torch.device,
                    example_ids: set[int] = frozenset()) -> Result:  # fmt: skip
    """Run every method and the deletion test on `waves` [cases, samples] (rows of `cases`)."""
    started = time.monotonic()
    model = model.to(device).eval()
    head = ScoreHead(model.backbone).eval()
    layer = last_conv_block(model.backbone)
    size = int(model.frontend.size)
    masks = occlusion_masks(size, settings.patch, settings.patch_stride, settings.band_rows,
                            settings.segments)  # fmt: skip
    mean_input = mean_input.to(device)
    rng = torch.Generator().manual_seed(settings.seed)
    n, m, f = len(cases), len(METHODS), len(settings.deletion_fractions)
    rows, cols = np.zeros((n, m, size), np.float32), np.zeros((n, m, size), np.float32)
    deletion = np.zeros((n, m + 1, f))
    extra = {k: np.zeros(n) for k in ("score_now", "ig_silence_steps", "ig_silence_error",
                                      "ig_mean_steps", "ig_mean_error")}  # fmt: skip
    ent = {k: np.zeros(n) for k in METHODS}
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    examples: dict[str, np.ndarray] = {}
    keys = (cases["group"] + "|" + cases["role"] + "|" + cases["version"].fillna("") + "|"
            + cases["generator"].astype(str)).to_numpy()  # fmt: skip
    bs = settings.batch_size
    for start in range(0, n, bs):
        idx = np.arange(start, min(start + bs, n))
        wave = torch.from_numpy(waves[idx]).float().to(device)
        with torch.no_grad():
            x = model.frontend(wave)
            extra["score_now"][idx] = head(x).cpu().numpy()
        maps = {"gradcam": gradcam(head, x, layer)}
        for name, base in (("ig_silence", torch.zeros_like(x[:1])), ("ig_mean", mean_input)):
            maps[name], used, err = integrated_gradients(
                head, x, base, settings.ig_steps, settings.ig_max_steps, settings.ig_tolerance,
                bs)  # fmt: skip
            extra[f"{name}_steps"][idx], extra[f"{name}_error"][idx] = used, err
        for name, mask_list in masks.items():
            maps[name] = occlusion(head, x, mask_list, settings.forward_batch, settings.amp)
        for j, name in enumerate(METHODS):
            p = normalised(maps[name])
            rows[idx, j] = p.sum(dim=3)[:, 0].cpu().numpy()
            cols[idx, j] = p.sum(dim=2)[:, 0].cpu().numpy()
            ent[name][idx] = entropy(p)
            deletion[idx, j] = deletion_curves(head, x, maps[name], settings.deletion_fractions,
                                               settings.deletion_block, None,
                                               settings.forward_batch, settings.amp)  # fmt: skip
            for i, k in zip(idx, keys[idx], strict=True):
                key = f"{k}|{name}"
                sums[key] = sums.get(key, 0) + p[i - start, 0].cpu()
                counts[key] = counts.get(key, 0) + 1
        random_drop = np.zeros((len(idx), f))
        regions = (size // settings.deletion_block) ** 2
        for _ in range(settings.random_orders):
            orders = torch.stack([torch.randperm(regions, generator=rng) for _ in idx]).to(device)
            random_drop += deletion_curves(head, x, maps["gradcam"], settings.deletion_fractions,
                                           settings.deletion_block, orders,
                                           settings.forward_batch, settings.amp)  # fmt: skip
        deletion[idx, m] = random_drop / settings.random_orders
        for i in idx:
            if int(cases["case_id"].iloc[i]) in example_ids:
                tag = f"{cases['case_id'].iloc[i]}|{cases['version'].iloc[i] or 'clip'}"
                examples[f"{tag}|input"] = x[i - start, 0].cpu().numpy()
                for name in METHODS:
                    examples[f"{tag}|{name}"] = maps[name][i - start, 0].cpu().numpy()
        print(f"attribution: {idx[-1] + 1}/{n} clips, {time.monotonic() - started:.0f} s",
              flush=True)  # fmt: skip
    table = cases.reset_index(drop=True).copy()
    for k, v in extra.items():
        table[k] = v
    fractions = np.asarray(settings.deletion_fractions)
    width = fractions[-1] - fractions[0]
    for j, name in enumerate([*METHODS, "random"]):
        table[f"deletion_auc_{name}"] = np.trapezoid(deletion[:, j], fractions, axis=1) / width
    for name in METHODS:
        table[f"entropy_{name}"] = ent[name]
    mean_maps = {k: (v / counts[k]).numpy() for k, v in sums.items()}
    return Result(table, rows, cols, deletion, mean_maps, counts, examples,
                  time.monotonic() - started)  # fmt: skip
