"""WP4 step 1: one CSV per experiment from the MLflow server.

A row is one finished, clean run. Evaluation rows are joined with their training run: its
experiment, model, seed and parameters (`param.*`), so that tables can group evaluations by the
model they evaluate. Of several evaluations of one run on one test set the newest is kept.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from mlflow.entities import Run
from mlflow.tracking import MlflowClient

from aigm.data.sources import FMC_GENERATORS

ID_COLUMNS = [
    "run_id", "experiment", "kind", "run_name", "start_time", "git_commit", "dirty", "machine",
    "image_tag", "gpu", "cache_sha256", "split_sha256", "testset", "baseline_testset", "eval_of",
    "registry_model", "train_experiment", "model", "seed", "train_generators",
    "held_out_generators", "config_sha256",
]  # fmt: skip
CLEAN = "tags.dirty = 'false' and attributes.status = 'FINISHED'"


def _row(run: Run, experiment: str) -> dict[str, object]:
    tags = run.data.tags
    row: dict[str, object] = {
        "run_id": run.info.run_id,
        "experiment": experiment,
        "run_name": run.info.run_name,
        "start_time": run.info.start_time,
        "split_sha256": ";".join(f"{k.removeprefix('split_sha256.')}={v}"
                                 for k, v in sorted(tags.items())
                                 if k.startswith("split_sha256.")),  # fmt: skip
    }
    for key in ("kind", "git_commit", "dirty", "machine", "image_tag", "gpu", "cache_sha256",
                "testset", "baseline_testset", "eval_of", "registry_model", "config_sha256",
                "train_generators"):  # fmt: skip
        row[key] = tags.get(key)
    row |= {f"param.{k}": v for k, v in run.data.params.items()}
    row |= dict(run.data.metrics)
    return row


def _join_training(row: dict, train: Run | None) -> dict:
    """Model, seed, training experiment and parameters of the run a row belongs to."""
    if train is None:
        return row
    params = train.data.params
    row["train_experiment"] = train.data.tags.get("experiment_name")
    row["model"] = params.get("model.name")
    row["seed"] = params.get("seed")
    row["train_generators"] = train.data.tags.get("train_generators")
    row["config_sha256"] = train.data.tags.get("config_sha256")
    for key, value in params.items():  # an eval's own params (testset, source_run) win
        row.setdefault(f"param.{key}", value)
    if row["train_generators"]:
        held = sorted(set(FMC_GENERATORS) - set(row["train_generators"].split(",")))
        row["held_out_generators"] = ",".join(held)
    return row


def export_experiment(client: MlflowClient, experiment: str,
                      train_cache: dict[str, Run] | None = None) -> pd.DataFrame:  # fmt: skip
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise ValueError(f"no experiment '{experiment}' on {client.tracking_uri}")
    runs = client.search_runs([found.experiment_id], CLEAN, max_results=50000,
                              order_by=["attributes.start_time ASC"])  # fmt: skip
    cache = {} if train_cache is None else train_cache
    rows = []
    for run in runs:
        if "kind" not in run.data.tags:
            continue
        row = _row(run, experiment)
        if row["kind"] == "train":
            cache[run.info.run_id] = run
            train = run
        else:
            source = row["eval_of"]
            if source and source not in cache:
                cache[source] = client.get_run(source)
            train = cache.get(source) if source else None
        rows.append(_join_training(row, train))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=ID_COLUMNS)
    for column in ID_COLUMNS:
        if column not in frame:
            frame[column] = None
    # the newest evaluation of a run on a test set wins (runs are sorted oldest first)
    keyed = frame["eval_of"].notna() & frame["testset"].notna()
    frame = pd.concat([frame[~keyed],
                       frame[keyed].drop_duplicates(["eval_of", "testset"], keep="last")])
    frame = frame.sort_values(["kind", "start_time"], kind="stable")
    params = sorted(c for c in frame.columns if c.startswith("param."))
    metrics = sorted(c for c in frame.columns if c not in ID_COLUMNS and c not in params)
    return frame[ID_COLUMNS + params + metrics].reset_index(drop=True)


def export(experiments: list[str], out: Path, client: MlflowClient | None = None) -> dict[str, int]:
    """Write `<out>/<experiment>.csv` for each experiment; returns the number of rows each."""
    client = client or MlflowClient()
    out.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Run] = {}
    written = {}
    for experiment in experiments:
        frame = export_experiment(client, experiment, cache)
        frame.to_csv(out / f"{experiment}.csv", index=False)
        written[experiment] = len(frame)
    return written


def load_results(results: Path, experiments: list[str]) -> pd.DataFrame:
    """The exported CSVs of `experiments` as one frame: id and parameter columns as the literal
    text MLflow holds ("None", "7000"), metrics as numbers."""
    frames = []
    for experiment in experiments:
        path = results / f"{experiment}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `aigm report` first")
        frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])
        for column in frame.columns:
            if column not in ID_COLUMNS and not column.startswith("param."):
                frame[column] = pd.to_numeric(frame[column]).astype(float)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
