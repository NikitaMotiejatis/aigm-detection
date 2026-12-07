"""E6 steps 4, 5, 6 (agreement), 7 (table) and 8: statistics and figures over the attribution runs.

Reads the newest clean `attribution` run per model from the E6 experiment, and the evaluations
on the `e6_bandstop_*` test sets. Only methods that pass the deletion test for a model are
compared for that model. Writes CSV tables and PDF figures, and logs them as one `aggregate` run.
"""

from __future__ import annotations

import json
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy import stats

from aigm.xai.attribute import METHODS

F_SP, MIN_LOG_HZ, MIN_LOG_MEL, LOGSTEP = 200.0 / 3, 1000.0, 15.0, np.log(6.4) / 27.0


def hz_to_mel(hz):
    """Slaney mel scale, as the frontend's MelSpectrogram (mel_scale="slaney")."""
    hz = np.asarray(hz, dtype=float)
    mel = hz / F_SP
    log = hz >= MIN_LOG_HZ
    return np.where(log, MIN_LOG_MEL + np.log(np.maximum(hz, 1e-9) / MIN_LOG_HZ) / LOGSTEP, mel)


def mel_to_hz(mel):
    mel = np.asarray(mel, dtype=float)
    return np.where(mel >= MIN_LOG_MEL, MIN_LOG_HZ * np.exp(LOGSTEP * (mel - MIN_LOG_MEL)),
                    F_SP * mel)  # fmt: skip


def row_frequencies(size: int = 224, n_mels: int = 128, f_min: float = 20.0,
                    f_max: float = 7000.0) -> np.ndarray:  # fmt: skip
    """Centre frequency of each input row: rows are the mel bands resized bilinearly."""
    centres = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)[1:-1])
    position = (np.arange(size) + 0.5) * n_mels / size - 0.5  # align_corners=False
    return np.interp(position, np.arange(n_mels), centres)


def band_labels(edges) -> list[str]:
    def short(hz):
        return f"{hz / 1000:g}k" if hz >= 1000 else f"{hz:g}"

    return [f"{short(a)}-{short(b)}" for a, b in zip(edges[:-1], edges[1:], strict=True)]


def band_shares(rows: np.ndarray, row_hz: np.ndarray, edges) -> np.ndarray:
    """[..., size] row profiles -> [..., bands] shares of attribution per frequency band."""
    which = np.clip(np.searchsorted(edges, row_hz, side="right") - 1, 0, len(edges) - 2)
    return np.stack([rows[..., which == b].sum(-1) for b in range(len(edges) - 1)], axis=-1)


def time_shares(cols: np.ndarray, segments: int = 10) -> np.ndarray:
    size = cols.shape[-1]
    edges = [round(i * size / segments) for i in range(segments + 1)]
    return np.stack([cols[..., a:b].sum(-1) for a, b in zip(edges[:-1], edges[1:], strict=True)],
                    axis=-1)  # fmt: skip


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def boot_diff(a: np.ndarray, b: np.ndarray | None, n_boot: int,
              rng: np.random.Generator) -> tuple[float, float]:  # fmt: skip
    """95 % CI of mean(a) - mean(b) (independent samples), or of mean(a) with b None (paired)."""
    draws = np.empty(n_boot)
    for i in range(n_boot):
        da = a[rng.integers(len(a), size=len(a))].mean()
        draws[i] = da if b is None else da - b[rng.integers(len(b), size=len(b))].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def features(table: pd.DataFrame, rows: np.ndarray, cols: np.ndarray, j: int, row_hz,
             edges) -> pd.DataFrame:  # fmt: skip
    """Per clip, for method index j: band shares, time shares (per second), entropy."""
    labels = band_labels(edges)
    bands = band_shares(rows[:, j], row_hz, edges)
    times = time_shares(cols[:, j])
    out = pd.DataFrame(bands, columns=[f"band {b}" for b in labels], index=table.index)
    for t in range(times.shape[1]):
        out[f"time {t}-{t + 1} s"] = times[:, t]
    out["entropy"] = table[f"entropy_{METHODS[j]}"].to_numpy()
    return out


def compare(model: str, table: pd.DataFrame, feats: dict[str, pd.DataFrame], methods,
            n_boot: int, seed: int) -> pd.DataFrame:  # fmt: skip
    """Failures against controls per group, method, version and feature (Mann-Whitney, Holm
    over the features of one group, method and version)."""
    rng = np.random.default_rng(seed)
    out = []
    for (group, version), part in table.groupby(["group", "version"], sort=False):
        fail, ctrl = part[part["role"] == "failure"], part[part["role"] == "control"]
        if len(fail) < 2 or len(ctrl) < 2:
            continue
        for method in methods:
            f = feats[method]
            rows = []
            for name in f.columns:
                a, b = f.loc[fail.index, name].to_numpy(), f.loc[ctrl.index, name].to_numpy()
                p = stats.mannwhitneyu(a, b).pvalue
                low, high = boot_diff(a, b, n_boot, rng)
                rows.append({"model": model, "group": group, "version": version, "method": method,
                             "feature": name, "n_failure": len(a), "n_control": len(b),
                             "mean_failure": a.mean(), "mean_control": b.mean(),
                             "difference": a.mean() - b.mean(), "ci_low": low, "ci_high": high,
                             "p": p})  # fmt: skip
            block = pd.DataFrame(rows)
            block["p_holm"] = holm(block["p"].to_numpy())
            out.append(block)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def paired(model: str, table: pd.DataFrame, feats: dict[str, pd.DataFrame], methods,
           n_boot: int, seed: int) -> pd.DataFrame:  # fmt: skip
    """F3: perturbed minus clean of the same clip, per role (Wilcoxon signed-rank, Holm)."""
    rng = np.random.default_rng(seed)
    out = []
    pairs = table[table["kind"] == "flip"]
    for (group, role), part in pairs.groupby(["group", "role"], sort=False):
        clean = part[part["version"] == "clean"].set_index("case_id")
        pert = part[part["version"] == "perturbed"].set_index("case_id")
        ids = clean.index.intersection(pert.index)
        if len(ids) < 2:
            continue
        for method in methods:
            f = feats[method]
            rows = []
            for name in f.columns:
                d = (f.loc[pert.loc[ids, "row_index"], name].to_numpy()
                     - f.loc[clean.loc[ids, "row_index"], name].to_numpy())  # fmt: skip
                p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d).pvalue
                low, high = boot_diff(d, None, n_boot, rng)
                rows.append({"model": model, "group": group, "role": role, "method": method,
                             "feature": name, "n": len(d), "mean_clean":
                             f.loc[clean.loc[ids, "row_index"], name].mean(),
                             "mean_perturbed": f.loc[pert.loc[ids, "row_index"], name].mean(),
                             "difference": d.mean(), "ci_low": low, "ci_high": high,
                             "p": p})  # fmt: skip
            block = pd.DataFrame(rows)
            block["p_holm"] = holm(block["p"].to_numpy())
            out.append(block)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def agreement(model: str, band: dict[str, np.ndarray], methods) -> pd.DataFrame:
    """Rank agreement of band profiles between methods: mean per-clip Spearman correlation, and
    the Spearman correlation of the mean profiles."""
    rows = []
    for m1, m2 in combinations(methods, 2):
        r1 = stats.rankdata(band[m1], axis=1)
        r2 = stats.rankdata(band[m2], axis=1)
        r1, r2 = r1 - r1.mean(1, keepdims=True), r2 - r2.mean(1, keepdims=True)
        denom = np.sqrt((r1**2).sum(1) * (r2**2).sum(1))
        per_clip = np.where(denom > 0, (r1 * r2).sum(1) / np.where(denom > 0, denom, 1), np.nan)
        rho = stats.spearmanr(band[m1].mean(0), band[m2].mean(0)).statistic
        rows.append({"model": model, "method_1": m1, "method_2": m2,
                     "spearman_per_clip_mean": float(np.nanmean(per_clip)),
                     "spearman_of_means": float(rho)})  # fmt: skip
    return pd.DataFrame(rows)


def band_removal(experiment: str, run_ids: dict[str, str], edges) -> pd.DataFrame:
    """EER on each `e6_bandstop_*` test set per model, from the newest clean evaluation."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    found = client.get_experiment_by_name(experiment)
    if found is None:
        return pd.DataFrame()
    query = ("tags.kind = 'eval' and tags.dirty = 'false' and attributes.status = 'FINISHED' "
             "and tags.testset LIKE 'e6_bandstop_%'")  # fmt: skip
    runs = client.search_runs([found.experiment_id], query, max_results=5000,
                              order_by=["attributes.start_time DESC"])  # fmt: skip
    by_run = {v: k for k, v in run_ids.items()}
    names = dict(zip([f"e6_bandstop_{b.replace('-', '_')}" for b in band_labels(edges)],
                     band_labels(edges), strict=True))  # fmt: skip
    rows, seen = [], set()
    for run in runs:
        model, testset = by_run.get(run.data.tags.get("eval_of")), run.data.tags["testset"]
        if model is None or (model, testset) in seen:
            continue
        seen.add((model, testset))
        m = run.data.metrics
        rows.append({"model": model, "band": names.get(testset, testset), "testset": testset,
                     "run": run.info.run_id[:8], "eer": m.get("eer"),
                     "baseline_eer": m.get("baseline_eer"), "eer_change": m.get("eer_change"),
                     "flip_rate_generated": m.get("flip_rate_generated"),
                     "flip_rate_real": m.get("flip_rate_real")})  # fmt: skip
    return pd.DataFrame(rows)


def latest_attribution_runs(experiment: str) -> dict[str, object]:
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise ValueError(f"no experiment '{experiment}'; run `aigm xai attribute` first")
    query = ("tags.kind = 'attribution' and tags.dirty = 'false' "
             "and attributes.status = 'FINISHED'")  # fmt: skip
    runs = client.search_runs([found.experiment_id], query, max_results=5000,
                              order_by=["attributes.start_time DESC"])  # fmt: skip
    newest: dict[str, object] = {}
    for run in runs:
        newest.setdefault(run.data.tags["model_key"], run)
    return newest


def figures(out: Path, model: str, table, feats, deletion, fractions, mean_maps, examples,
            method: str, edges) -> None:  # fmt: skip
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = band_labels(edges)
    groups = list(dict.fromkeys(table["group"]))
    # band and time profiles, failures against controls
    for kind, cols, xlabel in (("band", [f"band {b}" for b in labels], "band (Hz)"),
                               ("time", [c for c in feats[method].columns if c.startswith("time")],
                                "second")):  # fmt: skip
        fig, axes = plt.subplots(len(groups), 1, figsize=(7, 2.2 * len(groups)), squeeze=False)
        for ax, group in zip(axes[:, 0], groups, strict=True):
            part = table[table["group"] == group]
            versions = [v for v in dict.fromkeys(part["version"])]
            width = 0.8 / (2 * len(versions))
            for k, (version, role) in enumerate((v, r) for v in versions
                                                for r in ("failure", "control")):  # fmt: skip
                idx = part[(part["version"] == version) & (part["role"] == role)].index
                if len(idx) == 0:
                    continue
                values = feats[method].loc[idx, cols]
                x = np.arange(len(cols)) + (k - len(versions) + 0.5) * width
                ax.bar(x, values.mean(), width,
                       yerr=1.96 * values.std() / np.sqrt(len(values)),
                       label=f"{role} {version}".strip())  # fmt: skip
            ax.set_xticks(np.arange(len(cols)), [c.split(" ", 1)[1] for c in cols], fontsize=7)
            ax.set_title(f"{group}", fontsize=9)
            ax.set_ylabel("share", fontsize=8)
            ax.legend(fontsize=6)
        axes[-1, 0].set_xlabel(xlabel)
        fig.suptitle(f"{model}: {kind} profile ({method}), mean and 95 % interval", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"{kind}_profiles_{model}.pdf")
        plt.close(fig)
    # deletion curves
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for j, name in enumerate([*METHODS, "random"]):
        ax.plot(fractions, deletion[:, j].mean(0), label=name, ls="--" if name == "random" else "-")
    ax.set_xlabel("fraction of pixels removed")
    ax.set_ylabel("score drop")
    ax.legend(fontsize=7)
    ax.set_title(f"{model}: deletion test", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"deletion_{model}.pdf")
    plt.close(fig)
    # mean maps, failures and controls per group (weighted over generators)
    def mean_map(group, role, version):
        maps = [(v, n) for k, (v, n) in mean_maps.items()
                if k.split("|")[:3] == [group, role, version] and k.endswith(f"|{method}")]
        if not maps:
            return None
        return sum(v * n for v, n in maps) / sum(n for _, n in maps)

    panels = [(g, v) for g in groups for v in dict.fromkeys(table.loc[table["group"] == g,
                                                                      "version"])]  # fmt: skip
    fig, axes = plt.subplots(len(panels), 3, figsize=(8, 2.4 * len(panels)), squeeze=False)
    for (group, version), row in zip(panels, axes, strict=True):
        f, c = mean_map(group, "failure", version), mean_map(group, "control", version)
        for ax, image, title in ((row[0], f, "failures"), (row[1], c, "controls"),
                                 (row[2], None if f is None or c is None else f - c,
                                  "difference")):  # fmt: skip
            ax.axis("off")
            if image is not None:
                ax.imshow(image, origin="lower", aspect="auto",
                          cmap="RdBu_r" if title == "difference" else "magma")  # fmt: skip
            ax.set_title(f"{group} {version} {title}".replace("  ", " "), fontsize=7)
    fig.suptitle(f"{model}: mean |{method}| map (rows: 20 Hz-7 kHz, columns: 10 s)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"mean_maps_{model}.pdf")
    plt.close(fig)
    # individual examples: input and map
    tags = sorted({k.rsplit("|", 1)[0] for k in examples})[:6]
    if tags:
        fig, axes = plt.subplots(len(tags), 2, figsize=(6, 2.2 * len(tags)), squeeze=False)
        for tag, row in zip(tags, axes, strict=True):
            case = table[table["case_id"] == int(tag.split("|")[0])].iloc[0]
            row[0].imshow(examples[f"{tag}|input"], origin="lower", aspect="auto", cmap="gray")
            row[1].imshow(examples[f"{tag}|{method}"], origin="lower", aspect="auto",
                          cmap="RdBu_r")  # fmt: skip
            for ax in row:
                ax.axis("off")
            row[0].set_title(f"{case['group']} {case['role']} {case['generator']} "
                             f"{tag.split('|')[1]}", fontsize=7)  # fmt: skip
            row[1].set_title(method, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"examples_{model}.pdf")
        plt.close(fig)


def summarise_model(model: str, folder: Path, run, cfg: DictConfig, edges, row_hz) -> dict:
    """All tables of one model from its downloaded attribution artifacts."""
    table = pd.read_csv(folder / "cases.csv", dtype={"clip_id": str, "track_id": str},
                        keep_default_na=False)  # fmt: skip
    table["row_index"] = table.index
    profiles = np.load(folder / "profiles.npz")
    rows, cols = profiles["rows"], profiles["cols"]
    passing = [m for m in METHODS if run.data.metrics.get(f"{m}/passes", 0) == 1]
    feats = {m: features(table, rows, cols, METHODS.index(m), row_hz, edges) for m in METHODS}
    n_boot, seed = int(cfg.aggregate.n_boot), int(cfg.seed)
    faith = pd.DataFrame([{"model": model, "method": m, "run": run.info.run_id[:8],
                           **{k: run.data.metrics.get(f"{m}/{k}") for k in
                              ("deletion_auc", "faithfulness", "faithfulness_ci_low",
                               "faithfulness_ci_high", "passes")}} for m in METHODS])  # fmt: skip
    clean = table["version"].isin(["", "clean"])
    profile_rows = []
    for (group, role, version), part in table.groupby(["group", "role", "version"], sort=False):
        for m in METHODS:
            means = feats[m].loc[part.index].mean()
            profile_rows.append({"model": model, "group": group, "role": role,
                                 "version": version, "method": m, "n": len(part),
                                 **means.to_dict()})  # fmt: skip
    band = {m: band_shares(rows[clean.to_numpy(), METHODS.index(m)], row_hz, edges)
            for m in METHODS}  # fmt: skip
    return {
        "table": table, "feats": feats, "passing": passing, "faithfulness": faith,
        "profiles": pd.DataFrame(profile_rows),
        "comparisons": compare(model, table, feats, passing, n_boot, seed),
        "paired": paired(model, table, feats, passing, n_boot, seed),
        "agreement": agreement(model, band, passing),
        "mean_band": {m: band[m].mean(0) for m in METHODS},
        "deletion": profiles["deletion"], "fractions": profiles["fractions"],
        "mean_maps": dict(np.load(folder / "mean_maps.npz")),
        "map_counts": json.loads((folder / "map_counts.json").read_text()),
        "examples": dict(np.load(folder / "examples.npz")),
    }


def aggregate(cfg: DictConfig, out_dir: Path, log: bool = True) -> Path:
    import mlflow

    from aigm import tracking
    from aigm.train import select_device

    edges = list(cfg.aggregate.bands_hz)
    row_hz = row_frequencies()
    runs = latest_attribution_runs(cfg.experiment)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    tables: dict[str, list[pd.DataFrame]] = {k: [] for k in ("faithfulness", "profiles",
                                                             "comparisons", "paired",
                                                             "agreement")}  # fmt: skip
    run_ids, mean_band = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for model in [k for k in cfg.models if k in runs]:
            run = runs[model]
            local = mlflow.artifacts.download_artifacts(
                run_id=run.info.run_id, artifact_path="e6", dst_path=str(Path(tmp) / model))
            s = summarise_model(model, Path(local), run, cfg, edges, row_hz)
            run_ids[model] = run.data.tags["eval_of"]
            mean_band[model] = s["mean_band"]
            for k in tables:
                tables[k].append(s[k])
            method = cfg.aggregate.figure_method
            if method not in s["passing"]:
                method = s["passing"][0] if s["passing"] else method
            figures(out_dir / "figures", model, s["table"], s["feats"], s["deletion"],
                    s["fractions"], {k: (v, s["map_counts"][k]) for k, v in s["mean_maps"].items()},
                    s["examples"], method, edges)  # fmt: skip
            print(f"{model}: run {run.info.run_id[:8]}, passing methods {s['passing']}", flush=True)
    for name, parts in tables.items():
        frame = pd.concat([p for p in parts if not p.empty], ignore_index=True) \
            if any(not p.empty for p in parts) else pd.DataFrame()  # fmt: skip
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    removal = band_removal(cfg.aggregate.bandstop_experiment, run_ids, edges)
    removal.to_csv(out_dir / "band_removal.csv", index=False)
    link = []
    if not removal.empty:  # does the attribution share of a band predict the cost of removing it?
        labels = band_labels(edges)
        for model, part in removal.groupby("model"):
            change = part.set_index("band").reindex(labels)["eer_change"].to_numpy()
            for m in METHODS:
                ok = ~np.isnan(change)
                rho = stats.spearmanr(mean_band[model][m][ok], change[ok]) if ok.sum() > 2 else None
                link.append({"model": model, "method": m, "bands": int(ok.sum()),
                             "spearman": None if rho is None else float(rho.statistic),
                             "p": None if rho is None else float(rho.pvalue)})  # fmt: skip
    pd.DataFrame(link).to_csv(out_dir / "band_removal_vs_attribution.csv", index=False)
    print(f"written: {out_dir}", flush=True)
    if log:
        tags = tracking.run_tags("aggregate", select_device("cpu"), "", [])
        tags["experiment_name"] = cfg.experiment
        params = {f"attribution_run.{k}": v.info.run_id for k, v in runs.items()}
        tracking.write_outbox(cfg.experiment, "aggregate", tags, params,
                              {"models": float(len(run_ids))}, {"tables": out_dir})  # fmt: skip
        uploaded, pending = tracking.sync()
        print(f"outbox: {uploaded} uploaded, {pending} pending", flush=True)
    return out_dir
