"""WP4 step 2: figures (PDF) drawn from the traces of generated tables, so they show the same
numbers. One form: a heatmap of the table's cell means with the values written in."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def heatmap(trace: pd.DataFrame, out: Path, label: str, digits: int = 1,
            vmax: float | None = None, xlabel: str = "", ylabel: str = "") -> None:  # fmt: skip
    rows = list(dict.fromkeys(trace["row"]))
    columns = list(dict.fromkeys(trace["column"]))
    grid = trace.pivot(index="row", columns="column", values="mean").loc[rows, columns]
    values = grid.to_numpy(dtype=float)
    top = vmax if vmax is not None else np.nanmax(values)
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(columns), 0.8 + 0.38 * len(rows)))
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=top, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if np.isnan(value):
            continue
        dark = value > 0.6 * top
        ax.text(j, i, f"{value:.{digits}f}", ha="center", va="center", fontsize=8,
                color="white" if dark else "#1a1a1a")  # fmt: skip
    ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.tick_params(length=0)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label(label, fontsize=8)
    bar.ax.tick_params(labelsize=7)
    bar.outline.set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def build_figures(cfg, traces: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    written = []
    for name, spec in (cfg.get("figures") or {}).items():
        if spec.table not in traces:
            raise KeyError(f"figure '{name}' needs table '{spec.table}', which is not defined")
        path = out / f"{name}.pdf"
        heatmap(traces[spec.table], path, spec.get("label", ""), int(spec.get("digits", 1)),
                spec.get("vmax"), spec.get("xlabel", ""), spec.get("ylabel", ""))  # fmt: skip
        written.append(path)
    return written
