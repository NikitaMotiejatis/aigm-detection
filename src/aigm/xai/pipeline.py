"""E6 per model: select the cases, read their clips, attribute, log through the outbox."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from aigm import tracking
from aigm.data.cache import open_array, read_index
from aigm.data.dataset import ClipDataset
from aigm.models import build_model
from aigm.train import DataPaths, data_paths, select_device
from aigm.xai.attribute import METHODS, Settings, attribute_cases
from aigm.xai.select import rng_for, select_model


@dataclass
class Loaded:
    key: str
    run_id: str
    registry: str | None
    cfg: DictConfig
    checkpoint: dict
    threshold: float
    train_generators: list[str] | None


def load(key: str, spec) -> Loaded:
    if spec.get("registry"):
        tracking.pull()
        path, run_id = tracking.cached_model(spec.registry)
    else:
        run_id = str(spec.run)
        path = tracking.run_checkpoint(run_id)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(checkpoint["config"])
    cfg.processed_dir = os.environ.get("PROCESSED_DIR", "data/processed")
    generators = cfg.data.get("train_generators")
    return Loaded(key, run_id, spec.get("registry"), cfg, checkpoint,
                  float(checkpoint["val_threshold"]),
                  list(generators) if generators is not None else None)  # fmt: skip


def clip_dir(paths: DataPaths, perturbation: str) -> Path:
    return paths.perturbed / perturbation if perturbation else paths.processed


def read_waves(cases: pd.DataFrame, paths: DataPaths) -> np.ndarray:
    """Waveforms of the case rows, float32 in [-1, 1), from the cache or a perturbed set."""
    out = None
    for (perturbation, source), part in cases.groupby(["perturbation", "source"], sort=False):
        folder = clip_dir(paths, perturbation)
        if not (folder / f"{source}.i16").exists():
            hint = f"run `aigm perturb {perturbation}`" if perturbation else "check the cache"
            raise FileNotFoundError(f"{folder / source}.i16 is missing; {hint} on this machine")
        index = read_index(folder, source).set_index("clip_id")
        array = open_array(folder, source)
        rows = index.loc[part["clip_id"], "row"].to_numpy()
        data = np.asarray(array[np.sort(rows)], dtype=np.float32) / 32768.0
        data = data[np.argsort(np.argsort(rows))]  # back to the order of `part`
        if out is None:
            out = np.zeros((len(cases), data.shape[1]), np.float32)
        out[cases.index.get_indexer(part.index)] = data
    return out


def data_hash(cases: pd.DataFrame, paths: DataPaths) -> str:
    """Hash of the cache files read, as `resolve_sources` makes it, over every perturbed set."""
    plain = sorted(set(cases.loc[cases["perturbation"] == "", "source"]))
    parts = [tracking.check_cache(paths.processed, paths.manifest, plain)] if plain else []
    for (name, source), _ in cases[cases["perturbation"] != ""].groupby(["perturbation", "source"]):
        folder = paths.perturbed / name
        parts.append(f"{source}={name}:"
                     f"{tracking.check_cache(folder, folder / 'CACHE.sha256', [source])}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


@torch.no_grad()
def mean_input(model, loaded: Loaded, paths: DataPaths, count: int, seed: int,
               device: torch.device) -> torch.Tensor:  # fmt: skip
    """Mean backbone input over `count` of the model's training clips (IG baseline)."""
    cfg = loaded.cfg
    files = [paths.split(f) for f in cfg.data.train]
    dataset = ClipDataset(files, paths.processed, list(cfg.data.sources), loaded.train_generators)
    pick = np.sort(rng_for(seed, "mean_input", loaded.key).permutation(len(dataset))[:count])
    total = None
    model = model.to(device).eval()
    for start in range(0, len(pick), 64):
        wave = torch.stack([dataset[int(i)][0] for i in pick[start : start + 64]]).to(device)
        x = model.frontend(wave).sum(0, keepdim=True)
        total = x if total is None else total + x
    return total / len(pick)


def settings_from(cfg: DictConfig) -> Settings:
    a = cfg.attribution
    return Settings(batch_size=int(a.batch_size), forward_batch=int(a.forward_batch),
                    amp=bool(a.amp), deletion_block=int(a.deletion_block), ig_steps=int(a.ig_steps),
                    ig_max_steps=int(a.ig_max_steps), ig_tolerance=float(a.ig_tolerance),
                    patch=tuple(a.patch), patch_stride=tuple(a.patch_stride),
                    band_rows=int(a.band_rows), segments=int(a.segments),
                    deletion_fractions=tuple(a.deletion_fractions),
                    random_orders=int(a.random_orders), seed=int(cfg.seed))  # fmt: skip


def select_cases(cfg: DictConfig, loaded: Loaded, testsets_file: str) -> tuple[pd.DataFrame, dict]:
    testsets = OmegaConf.load(testsets_file)
    with tempfile.TemporaryDirectory() as tmp:
        return select_model(cfg, loaded.key, loaded.run_id, loaded.threshold,
                            loaded.train_generators, testsets, Path(tmp),
                            Path(loaded.cfg.data.root))  # fmt: skip


def example_ids(cases: pd.DataFrame, per_group: int) -> set[int]:
    first = cases.drop_duplicates("case_id").groupby(["group", "role"], sort=False).head(per_group)
    return set(first["case_id"].astype(int))


def faithfulness(table: pd.DataFrame, n_boot: int, seed: int) -> dict[str, float]:
    """Per method: deletion AUC minus that of random deletion, mean, 95 % CI and pass (1/0)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in METHODS:
        diff = (table[f"deletion_auc_{name}"] - table["deletion_auc_random"]).to_numpy()
        boots = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(n_boot)]
        low, high = np.quantile(boots, [0.025, 0.975])
        out |= {f"{name}/deletion_auc": float(table[f"deletion_auc_{name}"].mean()),
                f"{name}/faithfulness": float(diff.mean()), f"{name}/faithfulness_ci_low": low,
                f"{name}/faithfulness_ci_high": high, f"{name}/passes": float(low > 0)}  # fmt: skip
    out["random/deletion_auc"] = float(table["deletion_auc_random"].mean())
    return out


def run_model(cfg: DictConfig, key: str, testsets_file: str = "configs/testsets.yaml",
              limit: int | None = None, out_dir: Path | None = None,
              ) -> dict[str, float]:  # fmt: skip
    """Select, attribute and log one model. With `limit` (timing trial) only that many randomly
    chosen clips are attributed, the result goes to `out_dir` and nothing is logged."""
    loaded = load(key, cfg.models[key])
    cases, used = select_cases(cfg, loaded, testsets_file)
    if cases.empty:
        print(f"{key}: no cases", flush=True)
        return {}
    sizes = cases.drop_duplicates("case_id").groupby(["group", "role"]).size()
    print(f"{key}: " + ", ".join(f"{g}/{r} {n}" for (g, r), n in sizes.items()), flush=True)
    if limit:
        pick = np.sort(rng_for(int(cfg.seed), "trial", key).permutation(len(cases))[:limit])
        cases = cases.iloc[pick].reset_index(drop=True)
    paths = data_paths(loaded.cfg)
    cache_hash = data_hash(cases, paths)
    waves = read_waves(cases, paths)
    device = select_device("auto")
    model = build_model(loaded.cfg, pretrained=False)
    model.load_state_dict(loaded.checkpoint["state_dict"])
    baseline = mean_input(model, loaded, paths, int(cfg.attribution.mean_spectrogram_clips),
                          int(cfg.seed), device)  # fmt: skip
    result = attribute_cases(model, cases, waves, baseline, settings_from(cfg), device,
                             example_ids(cases, int(cfg.examples_per_group)))  # fmt: skip
    table = result.table
    metrics = faithfulness(table, int(cfg.aggregate.n_boot), int(cfg.seed))
    metrics |= {"cases": float(len(table)), "seconds": result.seconds,
                "seconds_per_clip": result.seconds / len(table),
                "score_diff_max": float((table["score_now"] - table["clip_score"]).abs().max()),
                "ig_unconverged": float(((table["ig_silence_error"] > cfg.attribution.ig_tolerance)
                                         | (table["ig_mean_error"] > cfg.attribution.ig_tolerance)
                                         ).mean())}  # fmt: skip
    sizes = table.drop_duplicates("case_id").groupby(["group", "role"]).size()
    metrics |= {f"{group}/{role}/cases": float(n) for (group, role), n in sizes.items()}

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(out_dir) if out_dir else Path(tmp) / "e6"
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / "cases.csv", index=False)
        np.savez_compressed(folder / "profiles.npz", rows=result.rows, cols=result.cols,
                            deletion=result.deletion, methods=np.array(METHODS),
                            fractions=np.array(cfg.attribution.deletion_fractions))  # fmt: skip
        np.savez_compressed(folder / "mean_maps.npz", **result.mean_maps)
        np.savez_compressed(folder / "examples.npz", **result.examples)
        np.save(folder / "mean_input.npy", baseline.cpu().numpy())
        (folder / "map_counts.json").write_text(json.dumps(result.map_counts, indent=1))
        (folder / "eval_runs.json").write_text(json.dumps(used, indent=1))
        if limit:
            print(f"{key}: trial of {len(table)} clips in {result.seconds:.0f} s "
                  f"({result.seconds / len(table):.2f} s per clip); written to {folder}",
                  flush=True)  # fmt: skip
            return metrics
        device_tags = tracking.run_tags("attribution", device, cache_hash, [])
        tags = device_tags | {"eval_of": loaded.run_id, "experiment_name": cfg.experiment,
                              "source_experiment": loaded.cfg.experiment, "model_key": key}
        if loaded.registry:
            tags["registry_model"] = loaded.registry
        if loaded.train_generators is not None:
            tags["train_generators"] = ",".join(loaded.train_generators)
        params = {"val_threshold": loaded.threshold, "model_key": key,
                  **{f"eval_run.{k}": v for k, v in used.items()},
                  **{f"attribution.{k}": str(v) for k, v in
                     OmegaConf.to_container(cfg.attribution).items()},
                  "max_per_group": cfg.max_per_group, "seed": cfg.seed}  # fmt: skip
        entry = tracking.write_outbox(cfg.experiment, f"attribution-{key}", tags, params, metrics,
                                      {"e6": folder})  # fmt: skip
    uploaded, pending = tracking.sync()
    hint = f" (run `aigm sync` later; newest: {entry.name})" if pending else ""
    print(f"outbox: {uploaded} uploaded, {pending} pending{hint}", flush=True)
    return metrics
