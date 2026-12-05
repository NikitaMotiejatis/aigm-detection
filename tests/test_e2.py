"""E2 sweeps: one generator per run, and leave-one-generator-out."""

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from aigm.config import load_config

from .test_pipeline import load_submit

REPO = Path(__file__).resolve().parents[1]
GENERATORS = sorted(set(pd.read_csv(REPO / "splits" / "fmc_train.csv")["generator"]) - {"real"})


def jobs(name: str):
    sweep = OmegaConf.load(REPO / "configs" / "sweeps.yaml")[name]
    return load_submit().expand(sweep, []), sweep


@pytest.mark.parametrize(("name", "size"), [("e2_cross_generator", 1), ("e2_leave_one_out", 4)])
def test_e2_sweep_covers_every_generator_model_and_seed(name, size):
    found, sweep = jobs(name)
    assert len(GENERATORS) == 5 and len(found) == 45
    assert len({job.config_sha256 for job in found}) == 45  # no run is skipped as a duplicate
    trained = Counter()
    for job in found:
        cfg = load_config(REPO / sweep.config, job.overrides)
        assert cfg.experiment == name
        used = list(cfg.data.train_generators)
        assert len(used) == size and set(used) <= set(GENERATORS)
        trained.update(set(GENERATORS) - set(used) if size > 1 else used)
    assert trained == {g: 9 for g in GENERATORS}  # trained on / held out: 3 models x 3 seeds
