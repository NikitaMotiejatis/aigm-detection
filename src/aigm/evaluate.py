"""Evaluate a stored checkpoint on a named test set (WP2 step 4)."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from aigm import tracking
from aigm.data.dataset import ClipDataset
from aigm.metrics import average_per_track, bootstrap_ci, eer, summarise
from aigm.models import build_model
from aigm.train import (
    DataPaths,
    clip_scores,
    data_paths,
    label_map,
    make_loader,
    predict,
    resolve_sources,
    select_device,
)


def group_metrics(tracks: pd.DataFrame, threshold: float, groups) -> dict[str, float]:
    """EER, AUC and TPR of groups of generated tracks against all real tracks (E4 breakdowns).

    `groups` maps a breakdown name to either a column of the clip table (`type: variant` splits
    Echoes into TTA and ATA) or to {group: [generators]}, which must cover every generator.
    Metrics are named `<breakdown>/<group>/<metric>`; EER and AUC are NaN without real tracks.
    """
    real, generated = tracks[tracks["label"] == 0], tracks[tracks["label"] == 1]
    result = {}
    for breakdown, spec in groups.items():
        if isinstance(spec, str):
            names = generated[spec]
        else:
            lookup = {g: group for group, members in spec.items() for g in members}
            names = generated["generator"].map(lookup)
            if names.isna().any():
                missing = sorted(set(generated.loc[names.isna(), "generator"]))
                raise ValueError(f"breakdown '{breakdown}' does not place generators {missing}")
        for group, part in generated.groupby(names):
            both = pd.concat([real, part])
            one = summarise(both["label"], both["score"], threshold)
            result |= {f"{breakdown}/{group}/{k}": one[k] for k in ("eer", "auc", "tpr")}
    return result


def metrics_for(clips: pd.DataFrame, threshold: float, n_boot: int, seed: int,
                groups=None) -> dict[str, float]:  # fmt: skip
    """Overall and per-generator metrics on track-averaged scores, and `groups` breakdowns."""
    tracks = average_per_track(clips)
    labels, scores = tracks["label"].to_numpy(), tracks["score"].to_numpy()
    result = summarise(labels, scores, threshold)
    low, high = bootstrap_ci(labels, scores, tracks["group_id"], lambda y, s: eer(y, s)[0],
                             n_boot=n_boot, seed=seed)  # fmt: skip
    result |= {"eer_ci_low": low, "eer_ci_high": high}
    real = tracks[tracks["label"] == 0]
    per_generator = []
    for generator, part in tracks[tracks["label"] == 1].groupby("generator"):
        both = pd.concat([real, part])
        one = summarise(both["label"], both["score"], threshold)
        result |= {f"{generator}/{k}": one[k] for k in ("eer", "auc", "tpr", "accuracy", "f1")}
        # MusicDET's evaluate.py reports, per generator, the better of the two score directions
        flipped = eer(both["label"], -both["score"])[0]
        result[f"{generator}/eer_best_direction"] = min(one["eer"], flipped)
        per_generator.append((one["eer"], result[f"{generator}/eer_best_direction"]))
    if per_generator:  # the mean over generators is how MusicDET's Table 1 summarises
        result["generator_mean_eer"] = float(np.mean([e for e, _ in per_generator]))
        result["generator_mean_eer_best_direction"] = float(np.mean([b for _, b in per_generator]))
    if groups:
        result |= group_metrics(tracks, threshold, groups)
    return result


def flip_table(base: pd.DataFrame, perturbed: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Tracks scored on the baseline and on the perturbed set, with `flip` and `shift` (E5, E6)."""
    after = average_per_track(perturbed)[["track_id", "score"]]
    both = average_per_track(base).merge(after, on="track_id", suffixes=("_base", ""))
    if len(both) != len(after):
        raise ValueError("the baseline test set does not contain the same tracks")
    both["flip"] = (both["score_base"] >= threshold) != (both["score"] >= threshold)
    both["shift"] = both["score"] - both["score_base"]
    return both


def flip_rates(base: pd.DataFrame, perturbed: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Share of tracks whose decision at `threshold` differs between two scorings of one set,
    the baseline's EER and the change of the EER against it."""
    both = flip_table(base, perturbed, threshold)
    base_eer = eer(both["label"], both["score_base"])[0]
    change = eer(both["label"], both["score"])[0] - base_eer
    result = {"baseline_eer": base_eer, "eer_change": change}
    for label, name in ((1, "generated"), (0, "real")):
        part = both[both["label"] == label]
        if len(part):
            result |= {f"flip_rate_{name}": float(part["flip"].mean()),
                       f"score_shift_{name}": float(part["shift"].mean())}  # fmt: skip
    for generator, part in both[both["label"] == 1].groupby("generator"):
        result[f"{generator}/flip_rate"] = float(part["flip"].mean())
    return result


def testset_dataset(testsets, name: str, paths: DataPaths) -> tuple[ClipDataset, str, list[Path]]:
    """The dataset of a named test set, the hash of the data it reads and its split files."""
    if name not in testsets:
        raise KeyError(f"no test set '{name}'; have {sorted(testsets)}")
    entry = testsets[name]
    files = [paths.split(f) for f in entry.splits]
    sources = list(entry.sources)
    generators = list(entry.generators) if entry.get("generators") is not None else None
    dirs, cache_hash = resolve_sources(paths, sources, entry.get("perturbation"))
    dataset = ClipDataset(files, paths.processed, sources, generators, source_dirs=dirs,
                          label_by_source=label_map(entry))  # fmt: skip
    return dataset, cache_hash, files


def evaluate_run(
    run_id: str | None,
    testset: str,
    testsets_file: str | Path = "configs/testsets.yaml",
    overrides: Sequence[str] = (),
    model_name: str | None = None,
    log_experiment: str | None = None,
) -> dict[str, float]:
    """Evaluate a run or a registry model. The result goes through the outbox (WP3 step 5).

    The result is logged to the experiment of the training run unless `log_experiment` is given.
    A test set with `baseline: <other test set>` also gets flip rates against that one.
    """
    tracking.pull()
    if model_name:
        local, run_id = tracking.cached_model(model_name)
    else:
        local = tracking.run_checkpoint(run_id)
    checkpoint = torch.load(local, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(checkpoint["config"])
    if not cfg.data.get("synthetic", False):  # the cache location belongs to this machine
        cfg.processed_dir = os.environ.get("PROCESSED_DIR", "data/processed")
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))

    testsets = OmegaConf.load(testsets_file)
    paths = data_paths(cfg)
    dataset, cache_hash, files = testset_dataset(testsets, testset, paths)
    baseline = testsets[testset].get("baseline")

    device = select_device(cfg.device)
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    loader = make_loader(dataset, cfg.train.eval_batch_size, int(cfg.data.num_workers), device,
                         int(cfg.seed))  # fmt: skip
    clips = clip_scores(dataset, predict(model, loader, device, bool(cfg.train.amp)))
    threshold = float(checkpoint["val_threshold"])
    result = metrics_for(clips, threshold, int(cfg.eval.n_boot), int(cfg.seed),
                         testsets[testset].get("groups"))  # fmt: skip
    flips = None
    if baseline:
        base_set, _, _ = testset_dataset(testsets, baseline, paths)
        base_loader = make_loader(base_set, cfg.train.eval_batch_size, int(cfg.data.num_workers),
                                  device, int(cfg.seed))  # fmt: skip
        base = clip_scores(base_set, predict(model, base_loader, device, bool(cfg.train.amp)))
        result |= flip_rates(base, clips, threshold)
        flips = flip_table(base, clips, threshold)

    experiment = log_experiment or cfg.experiment
    tags = tracking.run_tags("eval", device, cache_hash, files)
    tags |= {"eval_of": run_id, "testset": testset, "experiment_name": experiment,
             "source_experiment": cfg.experiment}  # fmt: skip
    if baseline:
        tags["baseline_testset"] = baseline
    if cfg.data.get("train_generators") is not None:  # E2: rows of the cross-generator matrix
        tags["train_generators"] = ",".join(cfg.data.train_generators)
    if model_name:
        tags["registry_model"] = model_name
    params = {"testset": testset, "source_run": run_id, "val_threshold": threshold,
              "checkpoint_epoch": checkpoint["epoch"]}  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        scores = Path(tmp) / f"{testset}.csv"
        clips.to_csv(scores, index=False)
        artifacts = {"scores": scores}
        if flips is not None:  # per track, baseline and perturbed score: the flips for E6
            artifacts["flips"] = Path(tmp) / f"{testset}_flips.csv"
            flips.to_csv(artifacts["flips"], index=False)
        metrics = {k: v for k, v in result.items() if np.isscalar(v)}
        entry = tracking.write_outbox(experiment, f"eval-{testset}-{run_id[:8]}", tags, params,
                                      metrics, artifacts)  # fmt: skip
    uploaded, pending = tracking.sync()
    hint = f" (run `aigm sync` later; newest: {entry.name})" if pending else ""
    print(f"outbox: {uploaded} uploaded, {pending} pending{hint}", flush=True)
    return result
