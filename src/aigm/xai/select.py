"""E6 step 2: failure cases and matched controls, from the stored per-clip scores.

A model's scores on a test set are those of its newest clean `eval` run (artifact
`scores/<testset>.csv`). Decisions are made per track, on the mean of its window scores, at the
model's validation threshold, as in the evaluation. One window per selected track is analysed.
Everything is seeded: the same scores and config give the same cases.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from aigm.metrics import average_per_track

CASE_COLUMNS = ["model", "group", "kind", "role", "case_id", "version", "testset", "source",
                "clip_id", "track_id", "generator", "label", "track_score", "clip_score",
                "threshold", "perturbation"]  # fmt: skip


def rng_for(seed: int, *names: str) -> np.random.Generator:
    digest = hashlib.sha256("/".join([str(seed), *names]).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def tracks_of(clips: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One row per track with its mean score, its decision and the source of its clips."""
    tracks = average_per_track(clips)
    source = clips.groupby("track_id", sort=False)["source"].first()
    tracks["source"] = tracks["track_id"].map(source)
    tracks["called"] = (tracks["score"] >= threshold).astype(int)
    tracks["correct"] = tracks["called"] == tracks["label"]
    return tracks.sort_values("track_id", kind="stable").reset_index(drop=True)


def allocate(counts: dict, total: int) -> dict:
    """Split `total` over strata in proportion to `counts` (largest remainder), never above them."""
    available = sum(counts.values())
    if available <= total:
        return dict(counts)
    exact = {k: total * c / available for k, c in counts.items()}
    quota = {k: int(np.floor(v)) for k, v in exact.items()}
    rest = sorted(counts, key=lambda k: (-(exact[k] - quota[k]), str(k)))
    for k in rest[: total - sum(quota.values())]:
        quota[k] += 1
    return quota


def match(failures: pd.DataFrame, controls: pd.DataFrame, limit: int,
          rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Equal numbers of failures and controls per stratum (label, source, generator), at most
    `limit` of each in total. A stratum without controls is dropped."""
    strata = ["label", "source", "generator"]
    pools = dict(list(controls.groupby(strata, sort=True)))
    fails = dict(list(failures.groupby(strata, sort=True)))
    counts = {k: min(len(part), len(pools[k])) for k, part in fails.items() if k in pools}
    chosen_f, chosen_c = [], []
    for key, n in sorted(allocate(counts, limit).items()):
        if n == 0:
            continue
        part = fails[key]
        chosen_f.append(part.iloc[np.sort(rng.permutation(len(part))[:n])])
        pool = pools[key]
        chosen_c.append(pool.iloc[np.sort(rng.permutation(len(pool))[:n])])
    if not chosen_f:
        return failures.iloc[:0], controls.iloc[:0]
    return pd.concat(chosen_f), pd.concat(chosen_c)


def one_window(clips: pd.DataFrame, track_ids, rng: np.random.Generator) -> pd.DataFrame:
    """One clip per track, chosen at random among its windows (the only one if there is one)."""
    rows = []
    for track_id in track_ids:
        part = clips[clips["track_id"] == track_id].sort_values("clip_id")
        rows.append(part.iloc[int(rng.integers(len(part)))])
    return pd.DataFrame(rows)


def _rows(tracks: pd.DataFrame, clips: pd.DataFrame, role: str, testset: str,
          version: str = "") -> pd.DataFrame:  # fmt: skip
    """Case rows for selected tracks; `clips` holds the chosen window of each track."""
    window = clips.set_index("track_id")
    t = tracks.set_index("track_id")
    ids = list(tracks["track_id"])
    return pd.DataFrame({
        "role": role, "version": version, "testset": testset,
        "source": window.loc[ids, "source"].to_numpy(),
        "clip_id": window.loc[ids, "clip_id"].to_numpy(),
        "track_id": ids, "generator": t.loc[ids, "generator"].to_numpy(),
        "label": t.loc[ids, "label"].to_numpy(), "track_score": t.loc[ids, "score"].to_numpy(),
        "clip_score": window.loc[ids, "score"].to_numpy(),
        "perturbation": window.loc[ids, "perturbation"].to_numpy(),
    })  # fmt: skip


def select_group(name: str, spec, scores: dict[str, pd.DataFrame], threshold: float,
                 train_generators: list[str] | None, limit: int, seed: int,
                 baselines: dict[str, str] | None = None) -> pd.DataFrame:  # fmt: skip
    """Cases of one group for one model. `scores` maps a test set to its clip scores (with
    `source` and `perturbation` columns); `baselines` maps a flip test set to its baseline."""
    kind, rng = spec.kind, rng_for(seed, name)
    if kind == "flip":
        testset = spec.testset
        base_name = (baselines or {})[testset]
        before, after = scores[base_name], scores[testset]
        t0, t1 = tracks_of(before, threshold), tracks_of(after, threshold)
        both = t0.merge(t1[["track_id", "score", "correct"]], on="track_id",
                        suffixes=("", "_after"))  # fmt: skip
        failures = both[both["correct"] & ~both["correct_after"]]
        controls = both[both["correct"] & both["correct_after"]]
        f, c = match(failures, controls, limit, rng)
        out = []
        for role, tracks in (("failure", f), ("control", c)):
            windows = one_window(before, tracks["track_id"], rng)
            ids = windows["clip_id"]
            perturbed = after.set_index("clip_id").loc[ids].reset_index()
            clean = _rows(tracks, windows, role, base_name, "clean")
            tracks_after = tracks.assign(score=tracks["score_after"])
            out += [clean, _rows(tracks_after, perturbed, role, testset, "perturbed")]
        cases = pd.concat(out, ignore_index=True)
    else:
        names = list(spec.testsets) if kind == "real_as_generated" else [spec.testset]
        frames = []
        for testset in [n for n in names if n in scores]:
            tracks = tracks_of(scores[testset], threshold).assign(testset=testset)
            if kind == "real_as_generated":
                tracks = tracks[tracks["label"] == 0]
            elif kind == "generated_as_real":
                tracks = tracks[tracks["label"] == 1]
            elif kind == "unseen_generated":
                if train_generators is None:
                    return pd.DataFrame(columns=CASE_COLUMNS)
                tracks = tracks[(tracks["label"] == 1)
                                & ~tracks["generator"].isin(train_generators)]  # fmt: skip
            else:
                raise ValueError(f"unknown group kind '{kind}'")
            frames.append(tracks)
        if not frames:
            return pd.DataFrame(columns=CASE_COLUMNS)
        tracks = pd.concat(frames, ignore_index=True)
        if tracks["track_id"].duplicated().any():
            raise ValueError(f"group {name}: a track is in more than one test set")
        f, c = match(tracks[~tracks["correct"]], tracks[tracks["correct"]], limit, rng)
        out = []
        for role, part in (("failure", f), ("control", c)):
            for testset, sub in part.groupby("testset", sort=True):
                windows = one_window(scores[testset], sub["track_id"], rng)
                out.append(_rows(sub, windows, role, testset))
        cases = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=CASE_COLUMNS)
    if cases.empty:
        return pd.DataFrame(columns=CASE_COLUMNS)
    pair = cases.groupby(["role", "track_id"], sort=False).ngroup()
    return cases.assign(group=name, kind=kind, threshold=threshold, case_id=pair)


def number_cases(groups: list[pd.DataFrame], model: str) -> pd.DataFrame:
    """Concatenate groups and give every case (a clip, or a clean/perturbed pair) one id."""
    groups = [g for g in groups if not g.empty]
    if not groups:
        return pd.DataFrame(columns=CASE_COLUMNS)
    cases = pd.concat(groups, ignore_index=True)
    cases["case_id"] = cases.groupby(["group", "role", "track_id"], sort=False).ngroup()
    cases["model"] = model
    return cases[CASE_COLUMNS]


# ---------------------------------------------------------------------------------- MLflow side


def testset_sources(testsets, name: str, root: Path = Path(".")) -> pd.DataFrame:
    """clip_id -> source and perturbed set, from the split files of a named test set."""
    entry = testsets[name]
    table = pd.concat([pd.read_csv(root / f, dtype={"clip_id": str}, keep_default_na=False)
                       for f in entry.splits])  # fmt: skip
    table = table[table["source"].isin(list(entry.sources))][["clip_id", "source"]]
    perturbation = entry.get("perturbation")
    if isinstance(perturbation, str):
        table["perturbation"] = perturbation
    else:
        names = dict(perturbation or {})
        table["perturbation"] = [names.get(source, "") for source in table["source"]]
    return table.drop_duplicates("clip_id")


def find_eval(client, run_id: str, testset: str, exclude: list[str]):
    """The newest clean, finished evaluation of a training run on a test set, or None."""
    experiments = [e.experiment_id for e in client.search_experiments()
                   if e.name not in set(exclude)]  # fmt: skip
    query = (f"tags.kind = 'eval' and tags.eval_of = '{run_id}' and tags.testset = '{testset}' "
             "and tags.dirty = 'false' and attributes.status = 'FINISHED'")
    runs = client.search_runs(experiments, query, order_by=["attributes.start_time DESC"],
                              max_results=1)  # fmt: skip
    return runs[0] if runs else None


def load_scores(run, testset: str, testsets, dst: Path, root: Path = Path(".")) -> pd.DataFrame:
    import mlflow

    local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id,
                                                artifact_path=f"scores/{testset}.csv",
                                                dst_path=str(dst))  # fmt: skip
    clips = pd.read_csv(local, dtype={"clip_id": str, "track_id": str, "group_id": str},
                        keep_default_na=False)  # fmt: skip
    clips = clips.merge(testset_sources(testsets, testset, root), on="clip_id", how="left",
                        validate="one_to_one")  # fmt: skip
    if clips["source"].isna().any():
        raise ValueError(f"scores of {run.info.run_id[:8]} on {testset} name clips that are not "
                         "in the test set's split files")  # fmt: skip
    return clips


def needed_testsets(cfg: DictConfig) -> list[str]:
    names = []
    for spec in cfg.groups.values():
        names += list(spec.testsets) if "testsets" in spec else [spec.testset]
    return list(dict.fromkeys(names))


def select_model(cfg: DictConfig, model: str, run_id: str, threshold: float,
                 train_generators: list[str] | None, testsets, dst: Path,
                 root: Path = Path(".")) -> tuple[pd.DataFrame, dict]:  # fmt: skip
    """All groups of one model; also returns the evaluation run used per test set."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    exclude = list(cfg.get("exclude_experiments", []))
    names = needed_testsets(cfg)
    baselines = {n: testsets[n].baseline for n in names if testsets[n].get("baseline")}
    used, scores = {}, {}
    for name in dict.fromkeys(names + list(baselines.values())):
        run = find_eval(client, run_id, name, exclude)
        if run is None:
            continue
        stored = float(run.data.params["val_threshold"])
        if not np.isclose(stored, threshold, rtol=1e-6):
            raise ValueError(f"eval run {run.info.run_id[:8]} used threshold {stored}, the "
                             f"checkpoint has {threshold}")  # fmt: skip
        used[name] = run.info.run_id
        scores[name] = load_scores(run, name, testsets, dst, root)
    groups = []
    for group, spec in cfg.groups.items():
        if spec.kind == "flip" and not {spec.testset, baselines.get(spec.testset)} <= set(scores):
            continue
        if spec.kind != "flip" and not any(t in scores for t in (
                list(spec.testsets) if "testsets" in spec else [spec.testset])):  # fmt: skip
            continue
        groups.append(select_group(group, spec, scores, threshold, train_generators,
                                   int(cfg.max_per_group), int(cfg.seed), baselines))  # fmt: skip
    return number_cases(groups, model), used


def load_config(path: str | Path) -> DictConfig:
    return OmegaConf.load(path)
