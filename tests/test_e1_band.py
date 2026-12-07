"""E1 band check: the 6.5 kHz low-pass built from the cache, and its sweep."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from aigm.config import load_config
from aigm.data.cache import open_array, read_index
from aigm.data.perturb import perturb
from aigm.data.prepare import convert_file

from .test_e3 import band_energy
from .test_pipeline import load_submit

REPO = Path(__file__).resolve().parents[1]
SPEC = OmegaConf.load(REPO / "configs" / "perturbations.yaml")["lowpass6500"]


@pytest.fixture(scope="module")
def narrow(cache, tmp_path_factory):
    cfg = OmegaConf.merge(cache, {"perturbed_dir": str(tmp_path_factory.mktemp("perturbed"))})
    spec = OmegaConf.merge(SPEC, {"splits": [str(Path(cache.splits.dir) / "fmc_test.csv")]})
    counts = perturb("narrow", spec, cfg, workers=2)
    return cfg, Path(cfg.perturbed_dir) / "narrow", counts


def test_cut_removes_the_band_and_keeps_the_rest(narrow):
    cfg, folder, counts = narrow
    split = pd.read_csv(Path(cfg.splits.dir) / "fmc_test.csv")
    assert counts == split["source"].value_counts().to_dict()
    for source in counts:
        index = read_index(folder, source)
        cached = read_index(cfg.processed_dir, source).set_index("clip_id")
        before = open_array(cfg.processed_dir, source)[cached.loc[index["clip_id"], "row"]] / 32768
        after = open_array(folder, source)[:] / 32768
        for a, b in zip(before, after, strict=True):
            # not -96 dB over the whole clip: cutting the filter tails at the clip edges leaks
            # (the cache's own 7.2 kHz cut behaves the same)
            assert band_energy(b, 6750, 7000) < 1e-3 * band_energy(a, 6750, 7000)
            assert np.corrcoef(a, b)[0, 1] > 0.99  # the tones sit below 3 kHz
            assert np.sqrt(np.mean(b**2)) == pytest.approx(np.sqrt(np.mean(a**2)), rel=1e-3)


def test_cut_from_the_cache_equals_the_cut_from_the_raw_file(narrow):
    """The cache's filter is flat where the narrower one passes, so the order does not matter."""
    cfg, folder, _ = narrow
    index = read_index(folder, "musiccaps")
    audio = OmegaConf.merge(cfg.audio, {"lowpass": {"passband_hz": 6300, "stopband_hz": 6700}})
    direct = convert_file(Path(cfg.raw_dir) / index["path"].iloc[0], audio)[0][0]
    from_cache = open_array(folder, "musiccaps")[0]
    diff = np.abs(direct.astype(int) - from_cache.astype(int))
    edge = 512  # where the cut filter tails of the two paths differ
    assert diff[edge:-edge].max() <= 3  # 16-bit rounding


def test_refuses_to_widen_the_band(cache, tmp_path):
    cfg = OmegaConf.merge(cache, {"perturbed_dir": str(tmp_path)})
    spec = OmegaConf.merge(SPEC, {"passband_hz": 7000, "stopband_hz": 7400})
    with pytest.raises(ValueError, match="can only be narrowed"):
        perturb("wide", spec, cfg, workers=1)


def test_e1_lowpass6500_sweep_is_e1_with_the_narrow_band():
    sweep = OmegaConf.load(REPO / "configs" / "sweeps.yaml")["e1_lowpass6500"]
    jobs = load_submit().expand(sweep, [])
    assert len(jobs) == 3
    cfg = load_config(REPO / sweep.config, jobs[0].overrides)
    e1 = load_config(REPO / "configs" / "e1_indomain.yaml", jobs[0].overrides)
    assert cfg.experiment == "e1_lowpass6500" and cfg.model.name == "resnet18"
    both = dict.fromkeys(["fakemusiccaps", "musiccaps"], "lowpass6500")
    assert dict(cfg.data.perturbation) == both
    assert cfg.frontend.f_max == SPEC.passband_hz
    for key in ("train", "model"):
        assert cfg[key] == e1[key]
    assert {k: v for k, v in cfg.frontend.items() if k != "f_max"} == \
        {k: v for k, v in e1.frontend.items() if k != "f_max"}  # fmt: skip
    testset = OmegaConf.load(REPO / "configs" / "testsets.yaml")["fmc_test_lowpass6500"]
    assert dict(testset.perturbation) == dict(cfg.data.perturbation)
