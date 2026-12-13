"""WP4 steps 2 and 4: LaTeX tables from the exported CSVs, each with a trace of its run ids.

A table in `configs/report.yaml` names the CSVs it reads (`from`), a filter (`where`), its rows
and its columns. A cell holds the runs that match the table's, the row's and the column's
filters; it shows the mean of one metric over them (normally the three seeds) and, when there
is more than one run, the standard deviation. Rows and columns are either a list of
`{label, where}` entries or `{by: <csv column>, values: [...], labels: {...}}`.

The metric name may contain `{field}` placeholders, filled per run from its CSV row (for
example `{held_out_generators}/eer`). Next to `<name>.tex` the builder writes `<name>.csv`
(what the table shows) and `<name>.trace.csv` (per cell: mean, sd, n and the run ids).
The `.tex` is a `table` float with the table's `caption` and `\\label{tab:<name>}` (or its
`label`, when the table sets one).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from aigm.report.export import load_results

LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                 "$": r"\$", "{": r"\{", "}": r"\}"}  # fmt: skip
TRACE_COLUMNS = ["table", "row", "column", "metric", "n", "mean", "sd", "shown", "run_ids"]


def escape(text: str) -> str:
    return "".join(LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def _plain(spec) -> object:
    return OmegaConf.to_container(spec, resolve=True) if OmegaConf.is_config(spec) else spec


def select(frame: pd.DataFrame, where: dict | None) -> pd.DataFrame:
    """Rows whose columns equal the given values (a list means any of them), compared as text;
    `None` matches a missing value."""
    mask = pd.Series(True, index=frame.index)
    for column, wanted in (where or {}).items():
        if column not in frame:
            raise KeyError(f"filter on '{column}', which no exported CSV has")
        wanted = wanted if isinstance(wanted, list) else [wanted]
        text = frame[column].astype("string")
        match = text.isin([str(v) for v in wanted if v is not None]).fillna(False)
        if None in wanted:  # null: the run does not have the field (e.g. an older parameter)
            match |= text.isna()
        mask &= match
    return frame[mask]


def axis(spec, frame: pd.DataFrame) -> list[dict]:
    """Expand a row or column specification into a list of {label, where, ...} entries."""
    spec = _plain(spec)
    if isinstance(spec, list):
        return [{"label": str(entry.get("label", "")), **entry} for entry in spec]
    by = spec["by"]
    values = spec.get("values") or sorted(frame[by].dropna().astype(str).unique())
    labels = spec.get("labels") or {}
    shared = {k: v for k, v in spec.items() if k not in ("by", "values", "labels")}
    return [{**shared, "label": str(labels.get(v, v)), "where": {by: v}} for v in values]


def metric_values(runs: pd.DataFrame, metric: str) -> tuple[list[str], np.ndarray, list[str]]:
    """Per run: the metric's name after filling placeholders, its value, the run id."""
    names, values, ids = [], [], []
    for _, run in runs.iterrows():
        name = metric.format(**{k: v for k, v in run.items() if "." not in str(k)})
        value = run.get(name, np.nan)
        if pd.notna(value):
            names.append(name)
            values.append(float(value))
            ids.append(str(run["run_id"]))
    return names, np.asarray(values, dtype=float), ids


def format_number(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def build_table(name: str, spec, frame: pd.DataFrame) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """The LaTeX tabular, the table as shown, and the trace of every cell."""
    base = select(frame, _plain(spec.get("where")))
    if base.empty:
        raise ValueError(f"table '{name}': no run matches its `where`")
    rows, columns = axis(spec.rows, base), axis(spec.columns, base)
    defaults = {"metric": spec.get("metric"), "scale": spec.get("scale", 1.0),
                "digits": spec.get("digits", 2), "best": spec.get("best"),
                "sd": spec.get("sd", True)}  # fmt: skip
    trace = []
    for row in rows:
        row_runs = select(base, row.get("where"))
        for col in columns:
            opts = {**defaults, **{k: v for k, v in col.items() if k in defaults}}
            if not opts["metric"]:
                raise ValueError(f"table '{name}', column '{col['label']}': no metric")
            runs = select(row_runs, col.get("where"))
            metrics, values, ids = metric_values(runs, opts["metric"])
            values = values * float(opts["scale"])
            mean = float(values.mean()) if len(values) else np.nan
            sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            digits = int(opts["digits"])
            shown = "--" if np.isnan(mean) else format_number(mean, digits)
            if opts["sd"] and not np.isnan(sd):
                shown += f" ± {format_number(sd, digits)}"
            trace.append({"table": name, "row": row["label"], "column": col["label"],
                          "metric": ";".join(sorted(set(metrics))) or opts["metric"],
                          "n": len(values), "mean": mean, "sd": sd, "shown": shown,
                          "run_ids": ";".join(ids), "_scale": float(opts["scale"]),
                          "_digits": digits, "_best": opts["best"]})  # fmt: skip
    cells = pd.DataFrame(trace)
    bold = _bold(cells, spec.get("bold", "column"))
    shown = cells.pivot(index="row", columns="column", values="shown")
    shown = shown.loc[[r["label"] for r in rows], [c["label"] for c in columns]]
    tex = _latex(name, spec, rows, columns, cells, bold)
    return tex, shown, cells[TRACE_COLUMNS + ["_scale"]].rename(columns={"_scale": "scale"})


def _bold(cells: pd.DataFrame, along: str) -> set[tuple[str, str]]:
    """Cells holding the best shown mean of their column (or row); ties are all bold."""
    if along not in ("column", "row"):
        return set()
    best = set()
    for _, group in cells.groupby("column" if along == "column" else "row", sort=False):
        group = group[group["mean"].notna() & group["_best"].isin(["min", "max"])]
        if len(group) < 2:
            continue
        rounded = group["mean"].round(group["_digits"].iloc[0])
        target = rounded.min() if group["_best"].iloc[0] == "min" else rounded.max()
        best |= {(r, c) for r, c in group.loc[rounded == target, ["row", "column"]].itertuples(
            index=False)}  # fmt: skip
    return best


def _latex_cell(cell: pd.Series, bold: bool) -> str:
    mean, _, sd = cell["shown"].partition(" ± ")
    text = rf"\textbf{{{mean}}}" if bold and mean != "--" else mean
    return f"{text} {{\\scriptsize $\\pm$ {sd}}}" if sd else text


def _latex(name: str, spec, rows, columns, cells: pd.DataFrame, bold: set) -> str:
    sources = ", ".join(f"results/{e}.csv" for e in spec["from"])
    lines = [f"% generated by `aigm report --tables` ({name}) from {sources}; do not edit",
             r"\begin{table}[htbp]", r"\centering"]
    if spec.get("caption"):
        lines.append(rf"\caption{{{escape(spec.caption)}}}")
    lines.append(rf"\label{{{spec.get('label', f'tab:{name}')}}}")
    lines += [r"\begin{tabular}{l" + "r" * len(columns) + "}", r"\toprule",
              " & ".join([escape(spec.get("row_header", ""))]
                         + [escape(c["label"]) for c in columns]) + r" \\",
              r"\midrule"]  # fmt: skip
    by_key = {(c["row"], c["column"]): c for _, c in cells.iterrows()}
    for row in rows:
        parts = [escape(row["label"])]
        for col in columns:
            key = (row["label"], col["label"])
            parts.append(_latex_cell(by_key[key], key in bold))
        lines.append(" & ".join(parts) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def build_tables(cfg, results: Path, out: Path) -> dict[str, pd.DataFrame]:
    """Write every table of the report config; returns the trace of each."""
    out.mkdir(parents=True, exist_ok=True)
    traces = {}
    for name, spec in cfg.tables.items():
        frame = load_results(results, list(spec["from"]))
        tex, shown, trace = build_table(name, spec, frame)
        (out / f"{name}.tex").write_text(tex)
        shown.to_csv(out / f"{name}.csv")
        trace.to_csv(out / f"{name}.trace.csv", index=False)
        traces[name] = trace
    return traces
