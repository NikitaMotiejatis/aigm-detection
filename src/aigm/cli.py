"""Entry point of the `aigm` command.

Subcommands are registered here as they are implemented; nothing is listed before it works.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from aigm import __version__

DATA_CONFIG = "configs/data.yaml"
MANIFEST = "splits/CACHE.sha256"


def _config(args: argparse.Namespace):
    from aigm.config import load_config

    return load_config(args.config, args.overrides)


def _audit(args: argparse.Namespace) -> int:
    from aigm.data.audit import audit

    summary = audit(_config(args), Path(args.out), args.workers)
    print(summary.to_string(index=False))
    print(f"\nwritten: {args.out}/audit.csv, {args.out}/audit_spectra.pdf")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from aigm.data.prepare import prepare
    from aigm.data.sources import SOURCES

    cfg = _config(args)
    for source in SOURCES if args.source == "all" else [args.source]:
        meta = prepare(source, cfg, force=args.force, workers=args.workers)
        print(f"{source}: {meta['clips']} clips from {meta['files']} files, "
              f"{meta['skipped']} skipped")  # fmt: skip
    return 0


def _make_splits(args: argparse.Namespace) -> int:
    from aigm.data.splits import make_splits

    print(make_splits(_config(args), force=args.force))
    return 0


def _data_manifest(args: argparse.Namespace) -> int:
    from aigm.data.cache import write_manifest

    n = write_manifest(Path(_config(args).processed_dir), Path(args.manifest))
    print(f"{args.manifest}: {n} files")
    return 0


def _data_verify(args: argparse.Namespace) -> int:
    from aigm.data.cache import read_manifest, verify

    processed = Path(_config(args).processed_dir)
    problems = verify(processed, Path(args.manifest))
    for problem in problems:
        print(problem)
    if problems:
        print(f"FAILED: {processed} does not match {args.manifest}")
        return 1
    print(f"OK: {len(read_manifest(Path(args.manifest)))} files in {processed} match "
          f"{args.manifest}")  # fmt: skip
    return 0


def _train(args: argparse.Namespace) -> int:
    from aigm.train import train

    print(train(_config(args)))
    return 0


def _eval(args: argparse.Namespace) -> int:
    from aigm import tracking
    from aigm.evaluate import evaluate_run

    testsets, log_experiment = list(args.testset or []), args.log_experiment
    if args.suite:
        from omegaconf import OmegaConf

        suite = OmegaConf.load(args.suite)
        tracking.pull()
        targets, missing = [], []
        for model in map(str, suite.models):  # the suite goes on while models are still missing
            if model.startswith("run:"):  # a training run that is not in the registry (E2, E6)
                targets.append((model.removeprefix("run:"), None))
                continue
            try:
                tracking.cached_model(model)
                targets.append((None, model))
            except FileNotFoundError:
                missing.append(model)
        testsets = testsets or [str(t) for t in suite.testsets]
        log_experiment = log_experiment or suite.experiment
    elif args.runs_of:
        targets = [(run_id, None) for run_id in tracking.finished_train_runs(args.runs_of)]
        if not targets:
            print(f"no finished clean training runs in '{args.runs_of}'")
            return 1
    elif args.model:
        targets = [(None, m) for m in args.model]
    else:
        targets = [(args.run_id, None)]
    if not testsets:
        print("no test set: give --testset, or --suite with `testsets`")
        return 2
    for run_id, model in targets:
        for testset in testsets:
            print(f"== {model or run_id} on {testset}", flush=True)
            result = evaluate_run(run_id, testset, args.testsets, args.overrides, model,
                                  log_experiment)  # fmt: skip
            for name, value in result.items():
                print(f"{name}: {value:.6f}")
    if args.suite and missing:
        print(f"not in the registry or the model cache, skipped: {', '.join(missing)}")
        return 1
    return 0


def _perturb(args: argparse.Namespace) -> int:
    from fnmatch import fnmatchcase

    from omegaconf import OmegaConf

    from aigm.data.perturb import perturb

    specs = OmegaConf.load(args.perturbations)
    pattern = "*" if args.name == "all" else args.name
    names = [n for n in specs if fnmatchcase(n, pattern)]
    if not names:
        print(f"no perturbation '{args.name}' in {args.perturbations}; have {sorted(specs)}")
        return 1
    for name in names:
        counts = perturb(name, specs[name], _config(args), force=args.force, workers=args.workers)
        print(f"{name}: " + ", ".join(f"{s} {n} clips" for s, n in counts.items()), flush=True)
    return 0


def _xai(args: argparse.Namespace) -> int:
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(args.config)
    models = args.model or list(cfg.models)
    unknown = [m for m in models if m not in cfg.models]
    if unknown:
        print(f"not in {args.config}: {', '.join(unknown)}; have {', '.join(cfg.models)}")
        return 1
    if args.xai_command == "aggregate":
        from aigm.xai.aggregate import aggregate

        aggregate(cfg, Path(args.out), log=not args.no_log)
        return 0
    from aigm import tracking
    from aigm.xai import pipeline

    tracking.pull()
    for key in models:
        if args.xai_command == "select":
            loaded = pipeline.load(key, cfg.models[key])
            cases, used = pipeline.select_cases(cfg, loaded, args.testsets)
            out = Path(args.out) / f"cases_{key}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            cases.to_csv(out, index=False)
            sizes = cases.drop_duplicates("case_id").groupby(["group", "role"]).size()
            print(f"== {key} (run {loaded.run_id[:8]}): {len(cases)} clips -> {out}")
            print(sizes.to_string() if len(sizes) else "no cases")
        else:
            out = Path(args.out) / key if args.limit else None
            pipeline.run_model(cfg, key, args.testsets, args.limit, out)
    return 0


def _pull(_: argparse.Namespace) -> int:
    from aigm import tracking

    if not tracking.server_reachable():
        print("MLflow server not reachable; the local model cache is unchanged")
        return 1
    pulled = tracking.pull()
    print(f"pulled: {', '.join(pulled)}" if pulled else "model cache is up to date")
    return 0


def _sync(_: argparse.Namespace) -> int:
    from aigm import tracking

    uploaded, pending = tracking.sync()
    print(f"outbox: {uploaded} uploaded, {pending} pending")
    return 1 if pending else 0


def _register(args: argparse.Namespace) -> int:
    from aigm import tracking

    chosen = tracking.register_best(args.experiment, args.suffix, args.by)
    for name, (run_id, version) in chosen.items():
        print(f"{name} version {version}: run {run_id}")
    return 0


def _report(args: argparse.Namespace) -> int:
    import shutil

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(args.config)
    results = Path(args.out)
    if not args.from_csv:
        from aigm import tracking
        from aigm.report.export import export

        pending = tracking.pending_entries()
        if pending:
            print(f"refused: {len(pending)} results wait in {tracking.outbox_dir()}; "
                  "run `aigm sync` first")  # fmt: skip
            return 1
        if not tracking.server_reachable():
            print("MLflow server not reachable; use --from-csv to rebuild tables only")
            return 1
        for experiment, n in export(list(cfg.experiments), results).items():
            print(f"{results / experiment}.csv: {n} runs")
    if not (args.tables or args.from_csv):
        return 0
    from aigm.report.figures import build_figures
    from aigm.report.tables import build_tables

    traces = build_tables(cfg, results, results / "tables")
    figures = build_figures(cfg, traces, results / "figures")
    print(f"{results / 'tables'}: {len(traces)} tables; {results / 'figures'}: "
          f"{len(figures)} figures")  # fmt: skip
    return 0


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=DATA_CONFIG, help=f"default: {DATA_CONFIG}")
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aigm",
        description="Experiments on detecting AI-generated music.",
    )
    parser.add_argument("--version", action="version", version=f"aigm {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("audit", help="statistics and mean spectra of the raw audio")
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=None)
    _add_config(p)
    p.set_defaults(run=_audit)

    p = sub.add_parser("prepare", help="convert a raw dataset into the processed cache")
    p.add_argument("source", choices=["fakemusiccaps", "musiccaps", "fma_small", "echoes", "all"])
    p.add_argument("--force", action="store_true", help="replace an existing cache")
    p.add_argument("--workers", type=int, default=None)
    _add_config(p)
    p.set_defaults(run=_prepare)

    p = sub.add_parser("make-splits", help="write the split files (run once, then committed)")
    p.add_argument("--force", action="store_true", help="replace existing split files")
    _add_config(p)
    p.set_defaults(run=_make_splits)

    data = sub.add_parser("data", help="checksums of the processed cache")
    data_sub = data.add_subparsers(dest="data_command", metavar="<command>", required=True)
    p = data_sub.add_parser("manifest", help="write the checksum manifest of the cache")
    p.add_argument("--manifest", default=MANIFEST)
    _add_config(p)
    p.set_defaults(run=_data_manifest)
    p = data_sub.add_parser("verify", help="compare the cache with the committed manifest")
    p.add_argument("--manifest", default=MANIFEST)
    _add_config(p)
    p.set_defaults(run=_data_verify)

    p = sub.add_parser("train", help="train one configuration and log it to MLflow")
    p.add_argument("--config", required=True)
    p.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides")
    p.set_defaults(run=_train)

    p = sub.add_parser("perturb", help="build a perturbed copy of test or training clips")
    p.add_argument("name", help="entry of the perturbations file, a pattern such as 'e5_*', "
                                "or `all`")
    p.add_argument("--perturbations", default="configs/perturbations.yaml")
    p.add_argument("--force", action="store_true", help="replace an existing perturbed set")
    p.add_argument("--workers", type=int, default=None)
    _add_config(p)
    p.set_defaults(run=_perturb)

    p = sub.add_parser("eval", help="evaluate a run's checkpoint on named test sets")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", dest="run_id", help="MLflow run id of training")
    which.add_argument("--runs-of", metavar="EXPERIMENT",
                       help="every finished clean training run of an experiment")
    which.add_argument("--suite", metavar="FILE",
                       help="registry models x test sets of an evaluation-only experiment "
                            "(configs/e4_echoes.yaml); models not cached yet are skipped")
    which.add_argument("--model", action="append",
                       help="registry model, `name` or `name/version`; repeat for several")
    p.add_argument("--testset", action="append",
                   help="test set name; repeat for several (with --suite: instead of its list)")
    p.add_argument("--testsets", default="configs/testsets.yaml")
    p.add_argument("--log-experiment", default=None,
                   help="MLflow experiment for the results (default: that of the training run)")
    p.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides")
    p.set_defaults(run=_eval)

    xai = sub.add_parser("xai", help="E6 attribution analysis of failure cases")
    xai_sub = xai.add_subparsers(dest="xai_command", metavar="<command>", required=True)
    for name, help_text, out in (
        ("select", "write the failure cases and controls per model (no GPU)", "outputs/e6"),
        ("attribute", "attribution maps and deletion test per model, logged to MLflow",
         "outputs/e6-trial"),
        ("aggregate", "statistics, band removal and figures over the attribution runs",
         "results/e6"),
    ):  # fmt: skip
        p = xai_sub.add_parser(name, help=help_text)
        p.add_argument("--config", default="configs/e6_attribution.yaml")
        p.add_argument("--model", action="append", help="model key of the config; repeat")
        p.add_argument("--testsets", default="configs/testsets.yaml")
        p.add_argument("--out", default=out)
        if name == "attribute":
            p.add_argument("--limit", type=int, default=None,
                           help="timing trial: attribute this many clips, write to --out, "
                                "log nothing")  # fmt: skip
        if name == "aggregate":
            p.add_argument("--no-log", action="store_true", help="write files only")
        p.set_defaults(run=_xai)

    p = sub.add_parser("pull", help="cache the current registry models locally")
    p.set_defaults(run=_pull)
    p = sub.add_parser("sync", help="upload results waiting in the outbox")
    p.set_defaults(run=_sync)
    p = sub.add_parser("register", help="register the best run per model of an experiment")
    p.add_argument("experiment")
    p.add_argument("--suffix", required=True, help="dataset part of the name, e.g. fmc")
    p.add_argument("--by", choices=["val_eer", "unseen_val_eer"], default="val_eer",
                   help="unseen_val_eer: mean fmc_val EER on generators not trained on (E2)")
    p.set_defaults(run=_register)

    p = sub.add_parser("report", help="results CSVs from MLflow; with --tables also LaTeX "
                                      "tables and figures")  # fmt: skip
    p.add_argument("--config", default="configs/report.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--tables", action="store_true", help="also write tables and figures")
    p.add_argument("--from-csv", action="store_true",
                   help="do not query MLflow: rebuild tables and figures from the CSVs in --out")
    p.set_defaults(run=_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
