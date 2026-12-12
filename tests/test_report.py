"""WP4: export from MLflow, tables, and the traceability of every table number (step 4)."""

import re
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from aigm import tracking
from aigm.cli import main
from aigm.report.export import load_results
from aigm.report.tables import build_tables

REPO = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def trace_problems(results: Path, tables: Path) -> list[str]:
    """Every cell of every table recomputed from the run ids its trace names, and every number
    in a .tex body found among the traced cells of that table."""
    problems = []
    for trace_file in sorted(tables.glob("*.trace.csv")):
        text = {c: str for c in ("row", "column", "metric", "shown", "run_ids")}
        trace = pd.read_csv(trace_file, dtype=text, keep_default_na=False, na_values=[""])
        name = trace_file.name.removesuffix(".trace.csv")
        exported = [p.stem for p in results.glob("*.csv")
                    if p.read_text().startswith("run_id,")]  # not audit.csv  # fmt: skip
        runs = load_results(results, exported)
        runs = runs.drop_duplicates("run_id").set_index("run_id")
        for _, cell in trace.iterrows():
            ids = [i for i in str(cell["run_ids"] or "").split(";") if i]
            if len(ids) != cell["n"]:
                problems.append(f"{name} {cell['row']}/{cell['column']}: n != number of run ids")
                continue
            missing = [i for i in ids if i not in runs.index]
            if missing:
                problems.append(f"{name} {cell['row']}/{cell['column']}: runs {missing} not in CSV")
                continue
            metrics = str(cell["metric"]).split(";")
            values = [runs.loc[i, m] for i in ids for m in metrics if m in runs.columns
                      and pd.notna(runs.loc[i, m])]  # fmt: skip
            values = np.asarray(values, dtype=float) * cell["scale"]
            if len(values) != len(ids):
                problems.append(f"{name} {cell['row']}/{cell['column']}: metric not in every run")
            elif not np.isclose(values.mean(), cell["mean"], rtol=1e-9, atol=1e-12):
                problems.append(f"{name} {cell['row']}/{cell['column']}: mean differs")
        shown = set()
        for text in trace["shown"].dropna():
            shown |= set(NUMBER.findall(text))
        body = (tables / f"{name}.tex").read_text().split(r"\midrule")[1]
        for line in body.splitlines():
            if "&" not in line:
                continue
            for cell_text in line.split("&")[1:]:  # the first cell is the row label
                for number in NUMBER.findall(cell_text):
                    if number not in shown:
                        problems.append(f"{name}: {number} in the .tex is not a traced value")
    return problems


def write_results(root: Path) -> None:
    rows = []
    for model, base in (("resnet18", 0.01), ("smallcnn", 0.03)):
        for seed in range(3):
            rows.append({"run_id": f"{model}{seed}", "experiment": "e1", "kind": "eval",
                         "testset": "fmc_test", "model": model, "seed": str(seed),
                         "held_out_generators": "audioldm2", "param.model.f_max_hz": "None",
                         "eer": base + 0.001 * seed, "auc": 0.99 - base,
                         "audioldm2/eer": base * 2})  # fmt: skip
    rows.append({"run_id": "old", "experiment": "e1", "kind": "eval", "testset": "fmc_test",
                 "model": "musicdet", "eer": 0.4})  # an older run without the parameter
    pd.DataFrame(rows).to_csv(root / "e1.csv", index=False)


SPEC = """
tables:
  t:
    from: [e1]
    where: {kind: eval}
    row_header: Model
    rows:
      by: model
      values: [resnet18, smallcnn]
      labels: {resnet18: ResNet18, smallcnn: Small_CNN}
    columns:
      - {label: EER (%), metric: eer, best: min}
      - {label: AUC, metric: auc, scale: 1, digits: 3, best: max}
      - {label: Held out, metric: "{held_out_generators}/eer"}
    scale: 100
  older:
    from: [e1]
    where: {kind: eval}
    rows: [{label: no parameter, where: {param.model.f_max_hz: null}},
           {label: with it, where: {param.model.f_max_hz: "None"}}]
    columns: [{label: EER, metric: eer}]
    sd: false
"""


def test_tables_show_mean_sd_bold_and_trace(tmp_path):
    write_results(tmp_path)
    traces = build_tables(OmegaConf.create(SPEC), tmp_path, tmp_path / "tables")
    shown = pd.read_csv(tmp_path / "tables" / "t.csv", index_col=0)
    assert shown.loc["ResNet18", "EER (%)"] == "1.10 ± 0.10"
    assert shown.loc["Small_CNN", "Held out"] == "6.00 ± 0.00"
    tex = (tmp_path / "tables" / "t.tex").read_text()
    assert r"\textbf{1.10} $\pm$ 0.10" in tex and r"\textbf{0.980}" in tex
    assert r"Small\_CNN" in tex and r"EER (\%)" in tex
    assert set(traces["t"]["n"]) == {3}
    older = traces["older"].set_index("row")
    assert older.loc["no parameter", "run_ids"] == "old"
    assert older.loc["with it", "n"] == 6
    assert trace_problems(tmp_path, tmp_path / "tables") == []

    # a number changed by hand in the .tex is caught
    (tmp_path / "tables" / "t.tex").write_text(tex.replace("1.10", "1.05"))
    assert any("1.05" in p for p in trace_problems(tmp_path, tmp_path / "tables"))


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("AIGM_GIT_COMMIT", "abc123")
    monkeypatch.setenv("AIGM_GIT_DIRTY", "false")
    monkeypatch.setenv("AIGM_MACHINE", "test-machine")
    mlflow.set_tracking_uri(uri)
    assert main(["train", "--config", str(REPO / "configs" / "smoke.yaml")]) == 0
    run = mlflow.search_runs(experiment_names=["smoke"], output_format="list")[0]
    for _ in range(2):  # evaluated twice: only the newer evaluation is exported
        assert main(["eval", "--run", run.info.run_id, "--testset", "smoke_val",
                     "--testsets", str(REPO / "configs" / "testsets.yaml")]) == 0  # fmt: skip
    monkeypatch.setenv("AIGM_GIT_DIRTY", "true")
    assert main(["train", "--config", str(REPO / "configs" / "smoke.yaml"), "seed=1"]) == 0
    return run


def test_report_exports_clean_runs_and_builds_tables(store, tmp_path):
    config = tmp_path / "report.yaml"
    config.write_text("""
experiments: [smoke]
tables:
  smoke:
    from: [smoke]
    where: {kind: eval}
    rows: {by: model}
    columns: [{label: EER (%), metric: eer}]
    scale: 100
figures:
  smoke: {table: smoke, label: EER (%)}
""")
    out = tmp_path / "results"
    assert main(["report", "--config", str(config), "--out", str(out), "--tables",
                 "--copy-to", str(tmp_path / "thesis")]) == 0  # fmt: skip
    frame = load_results(out, ["smoke"])
    assert sorted(frame["kind"]) == ["eval", "train"]  # dirty run left out, one eval kept
    evals = frame[frame["kind"] == "eval"].iloc[0]
    assert evals["eval_of"] == store.info.run_id and evals["model"] == "smallcnn"
    assert evals["seed"] == "0" and evals["train_experiment"] == "smoke"
    assert evals["git_commit"] == "abc123" and evals["machine"] == "test-machine"
    assert "smoke_val.csv=" in evals["split_sha256"] or "val.csv=" in evals["split_sha256"]
    assert (tmp_path / "thesis" / "tables" / "smoke.tex").exists()
    assert (tmp_path / "thesis" / "figures" / "smoke.pdf").exists()
    assert trace_problems(out, out / "tables") == []


def test_report_refuses_while_outbox_holds_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracking.write_outbox("smoke", "pending", {}, {}, {"eer": 0.1}, {})
    assert main(["report", "--config", str(REPO / "configs" / "report.yaml"),
                 "--out", str(tmp_path / "results")]) == 1  # fmt: skip
    assert not (tmp_path / "results").exists()


@pytest.mark.skipif(not (REPO / "results" / "tables").exists(), reason="no generated tables")
def test_committed_tables_trace_to_runs_in_the_csvs():
    assert trace_problems(REPO / "results", REPO / "results" / "tables") == []
