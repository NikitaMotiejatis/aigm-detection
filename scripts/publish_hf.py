#!/usr/bin/env python
"""Publication on the Hugging Face Hub (WP4 step 5), run once by hand after the tables are final.

For each registry model in the local model cache (`aigm pull`) this builds a repository folder
under --out: the weights as safetensors, the resolved config, the split files with their hashes,
the results tables as CSV and a model card generated from results/*.csv. No audio and no MLflow
history. Without --upload nothing leaves the machine; with it, each folder goes to a *private*
model repository `<namespace>/aigm-<model>` (created if missing), so that both authors can read
the cards before anything is made public.

    uv run --group publish python scripts/publish_hf.py                      # build only
    uv run --group publish python scripts/publish_hf.py --upload --namespace <hf user or org>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from aigm import tracking
from aigm.report.export import ID_COLUMNS

REPO = Path(__file__).resolve().parents[1]
LICENCE = "cc-by-nc-4.0"
EVAL_COLUMNS = {"eer": "EER %", "auc": "AUC", "tpr": "TPR %", "fpr": "FPR %"}

CONFOUND = """\
The real music in these experiments has a lossy-codec history (MusicCaps comes from YouTube, FMA
is MP3), while the generated class (FakeMusicCaps) is raw model output. Both classes were
resampled to 16 kHz and low-passed at the same cutoff (7.2 kHz, mel features up to 7 kHz) to
remove the most obvious difference. Experiment E7 transcoded the generated clips (AAC, Opus) and
found that the supervised models do not rely on the codec difference; the zero-shot MusicDET
models, however, react to a resampling fingerprint (E3). Read the numbers above with this in
mind."""

INTENDED_USE = """\
Research on detecting AI-generated music: reproducing the course-work results, and comparing
attribution methods. Not suitable for deciding whether a given piece of music is AI-generated:
the detectors fail on generators they were not trained on (E2, E4: Echoes) and under pitch shift
and added noise (E5)."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results(results: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={c: "string" for c in ID_COLUMNS}, low_memory=False)
              for p in sorted(results.glob("*.csv"))]  # fmt: skip
    if not frames:
        raise SystemExit(f"no results CSVs in {results}; run `aigm report --tables` first")
    return pd.concat(frames, ignore_index=True)


def percent(value: float, column: str) -> str:
    if pd.isna(value):
        return "–"
    return f"{value:.4f}" if column == "auc" else f"{100 * value:.2f}"


def model_card(name: str, version: str, run_id: str, cfg: dict, meta: dict,
               results: pd.DataFrame) -> str:  # fmt: skip
    train = results[(results["run_id"] == run_id) & (results["kind"] == "train")]
    commit = train["git_commit"].iloc[0] if len(train) else "see MLflow run"
    evals = results[(results["eval_of"] == run_id) & (results["kind"] == "eval")]
    evals = evals.drop_duplicates(["testset"], keep="last").sort_values("testset")
    data = cfg.get("data", {})
    generators = data.get("train_generators") or "all five FakeMusicCaps generators"
    if data.get("train_real_only"):
        generators = "none (trained on real music only)"
    lines = [
        "---", f"license: {LICENCE}", "library_name: pytorch",
        "tags: [audio-classification, ai-generated-music-detection]", "---", "",
        f"# {name} (registry version {version})", "",
        f"Detector of AI-generated music, model family `{cfg['model']['name']}`, from the "
        f"experiment `{cfg['experiment']}` (seed {cfg.get('seed')}). Training run `{run_id}`, "
        f"code commit `{commit}`.", "",
        "## Input and output", "",
        f"Mono waveform at {cfg.get('frontend', {}).get('sample_rate', 16000)} Hz, 10 s clips, "
        "low-passed at 7.2 kHz; the spectrogram front end is part of the model (`config.yaml`). "
        "The output is "
        "a score; a clip is called generated when the score is at or above the validation "
        f"threshold {meta['val_threshold']:.4g} (`meta.json`).", "",
        "## Training data", "",
        f"- Sources: {', '.join(data.get('sources', []))}",
        f"- Generated training generators: {generators}",
        f"- Split files: {', '.join(data.get('train', []) + data.get('val', []))} (in `splits/`, "
        "hashes in `splits/SHA256SUMS`). MusicCaps and FakeMusicCaps are split by YouTube id, so a "
        "real clip and the clips generated from its caption are on the same side; FMA by artist.",
        "- No audio is distributed here. FakeMusicCaps is CC BY-NC 4.0, Echoes CC BY-SA 4.0, FMA "
        "per-track Creative Commons.", "",
        "## Evaluation", "",
        "Track-level metrics; TPR and FPR at the validation threshold.", "",
    ]  # fmt: skip
    if len(evals):
        lines.append("| Test set | Experiment | " + " | ".join(EVAL_COLUMNS.values()) + " |")
        lines.append("|---" * (2 + len(EVAL_COLUMNS)) + "|")
        for _, row in evals.iterrows():
            cells = [percent(row.get(c), c) for c in EVAL_COLUMNS]
            lines.append(f"| `{row['testset']}` | {row['experiment']} | {' | '.join(cells)} |")
    else:
        lines.append("No evaluation of this run is in the results CSVs.")
    lines += ["", "The thesis tables are in `results/` as CSV.", "",
              "## The codec confound", "", CONFOUND, "",
              "## Intended use and limitations", "", INTENDED_USE, "",
              "## Loading", "",
              "```python",
              "from safetensors.torch import load_file",
              "from omegaconf import OmegaConf",
              "from aigm.models import build_model  # this repository's code, at the commit above",
              "",
              "cfg = OmegaConf.load('config.yaml')",
              "model = build_model(cfg, pretrained=False)",
              "model.load_state_dict(load_file('model.safetensors'))",
              "```", "",
              f"## Licence\n\n{LICENCE.upper()}.", ""]  # fmt: skip
    return "\n".join(lines)


def build(name: str, out: Path, results: pd.DataFrame, tables: Path) -> Path:
    from safetensors.torch import save_file

    checkpoint_path, run_id = tracking.cached_model(name)
    version = checkpoint_path.parent.name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    target = out / name
    if target.exists():
        shutil.rmtree(target)
    (target / "splits").mkdir(parents=True)

    state = {k: v.detach().clone().contiguous() for k, v in checkpoint["state_dict"].items()}
    save_file(state, target / "model.safetensors")
    cfg = dict(checkpoint["config"])
    for local in ("processed_dir", "perturbed_dir"):  # paths of one machine
        cfg.pop(local, None)
    (target / "config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(cfg)))
    meta = {"registry_model": name, "registry_version": version, "run_id": run_id,
            "val_threshold": float(checkpoint["val_threshold"]),
            "checkpoint_epoch": checkpoint.get("epoch")}  # fmt: skip
    (target / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    sums = []
    for split in sorted((REPO / "splits").glob("*.csv")) + [REPO / "splits" / "SPLITS.md"]:
        shutil.copy2(split, target / "splits" / split.name)
        sums.append(f"{sha256(split)}  {split.name}\n")
    (target / "splits" / "SHA256SUMS").write_text("".join(sums))
    if tables.exists():
        shutil.copytree(tables, target / "results", ignore=shutil.ignore_patterns(
            "*.tex", "*.trace.csv"))  # fmt: skip
    (target / "README.md").write_text(model_card(name, version, run_id, cfg, meta, results))
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", action="append",
                        help="registry model; repeat (default: every model in the cache)")
    parser.add_argument("--results", default=str(REPO / "results"))
    parser.add_argument("--out", default=str(REPO / "outputs" / "hf"))
    parser.add_argument("--upload", action="store_true", help="upload to private Hub repos")
    parser.add_argument("--namespace", help="Hub user or organisation (with --upload)")
    args = parser.parse_args()
    if args.upload and not args.namespace:
        parser.error("--upload needs --namespace")

    tracking.pull()
    names = args.model or sorted(p.parent.parent.name
                                 for p in tracking.models_dir().glob("*/*/meta.json")
                                 if p.parent.parent.name != "runs")  # fmt: skip
    names = list(dict.fromkeys(names))
    results = load_results(Path(args.results))
    folders = [build(n, Path(args.out), results, Path(args.results) / "tables") for n in names]
    for folder in folders:
        print(f"built {folder}")
    if not args.upload:
        print("nothing uploaded; read the model cards, then repeat with --upload --namespace ...")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    for folder in folders:
        repo_id = f"{args.namespace}/aigm-{folder.name}"
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model",
                          commit_message="Publish model, config, splits and card")  # fmt: skip
        print(f"uploaded {repo_id} (private)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
