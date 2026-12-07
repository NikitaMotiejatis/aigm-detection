"""E3 MusicDET: the ported flow, zero-shot and class-conditional training, the E3 sweeps."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from aigm.cli import main
from aigm.config import load_config
from aigm.data.dataset import ClipDataset
from aigm.data.perturb import perturb
from aigm.evaluate import metrics_for
from aigm.models import build_model, is_flow, score
from aigm.models.musicdet import CROP, MusicDET

from .test_pipeline import load_submit

REPO = Path(__file__).resolve().parents[1]
E3 = ["e3_musicdet_zeroshot_musiccaps", "e3_musicdet_zeroshot_fma", "e3_musicdet_classcond",
      "e3_musicdet_nolowpass"]


def small(**kwargs) -> MusicDET:
    torch.manual_seed(0)
    return MusicDET(hidden=16, **kwargs)


def test_flow_gives_one_finite_nll_per_clip_and_trains():
    model = small()
    wave = torch.randn(4, 160_000) * 0.1
    nll = model(wave, torch.tensor([0, 0, 1, 1]))
    assert nll.shape == (4,) and torch.isfinite(nll).all()
    nll.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_score_is_the_nll_under_the_real_prior():
    model = small()
    wave = torch.randn(3, 160_000) * 0.1
    model(wave)  # initialises ActNorm
    model.eval()
    with torch.no_grad():
        real = model(wave, torch.zeros(3, dtype=torch.long))
        fake = model(wave, torch.ones(3, dtype=torch.long))
        assert torch.equal(score(model, wave), real)
        assert not torch.allclose(real, fake)
        assert torch.equal(model.score(wave), model.score(wave))  # evaluation is deterministic


def test_evaluation_crops_and_scaling():
    model = small(eval_windows=3)
    model(torch.randn(2, 160_000))
    model.eval()
    wave = torch.randn(2, 160_000) * 0.1
    with torch.no_grad():
        crops = model._crops(wave)
        assert crops.shape == (2, 3, CROP)
        for i, part in ((0, wave[:, :CROP]), (2, wave[:, -CROP:])):  # first and last 4 s
            assert torch.allclose(crops[:, i], part / part.pow(2).mean(-1, True).add(1e-8).sqrt())
        assert torch.allclose(model.score(wave), model.score(wave * 3), atol=1e-4)  # RMS 1
        assert torch.isfinite(model.score(torch.randn(2, 30_000))).all()  # short: zero-padded


def test_untrained_flow_refuses_to_score():
    with pytest.raises(RuntimeError, match="ActNorm"):
        small().eval()(torch.randn(1, 160_000))


@pytest.mark.parametrize("name", E3)
def test_e3_sweeps_build_musicdet_with_upstream_settings(name):
    sweep = OmegaConf.load(REPO / "configs" / "sweeps.yaml")[name]
    found = load_submit().expand(sweep, [])
    assert len(found) == 3 and len({job.config_sha256 for job in found}) == 3
    cfg = load_config(REPO / sweep.config, found[0].overrides)
    assert cfg.experiment == name
    assert is_flow(build_model(cfg))
    assert cfg.data.get("train_real_only", False) == (name != "e3_musicdet_classcond")
    assert cfg.model.f_max_hz == (None if name == "e3_musicdet_nolowpass" else 7000)
    assert (cfg.train.optimizer, cfg.train.lr, cfg.train.batch_size) == ("adam", 0.0005, 64)


def test_fma_real_test_set_exists():
    entry = OmegaConf.load(REPO / "configs" / "testsets.yaml")["fmc_test_fma_real"]
    assert list(entry.sources) == ["fakemusiccaps", "fma_small"]


@pytest.mark.parametrize("real_only", [True, False])
def test_smoke_musicdet_train_then_eval_reproduces_validation_eer(tmp_path, monkeypatch, real_only):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    overrides = ["model.name=musicdet", "model.hidden=16", "train.optimizer=adam",
                 "train.schedule=constant", "train.grad_clip=100",
                 f"data.train_real_only={str(real_only).lower()}"]  # fmt: skip
    assert main(["train", "--config", str(REPO / "configs" / "smoke.yaml"), *overrides]) == 0
    run = mlflow.search_runs(experiment_names=["smoke"], output_format="list")[0]
    assert run.info.status == "FINISHED"
    assert (run.data.tags.get("train_real_only") == "true") == real_only
    testsets = str(REPO / "configs" / "testsets.yaml")
    run_id = run.info.run_id
    assert main(["eval", "--run", run_id, "--testset", "smoke_val", "--testsets", testsets]) == 0
    runs = mlflow.search_runs(experiment_names=["smoke"], output_format="list",
                              filter_string=f"tags.eval_of = '{run_id}'")  # fmt: skip
    assert runs[0].data.metrics["eer"] == pytest.approx(run.data.metrics["best_val_eer"], abs=1e-9)


def test_band_cut_shrinks_the_flow_input():
    full, cut = small(), small(f_max_hz=7000)
    assert (full.bins, full.flow.shape) == (257, (32, 64, 100))
    assert (cut.bins, cut.flow.shape) == (225, (32, 56, 100))
    assert torch.isfinite(cut(torch.randn(2, 160_000))).all()
    with pytest.raises(ValueError, match="divisible"):
        MusicDET(hidden=16, f_max_hz=6220)  # 200 bins -> height 49


def test_best_direction_eer_counts_an_inverted_generator_as_detected():
    rng = np.random.default_rng(0)
    rows = [("real", 0, rng.normal(0, 1)) for _ in range(200)]
    rows += [("higher", 1, rng.normal(3, 1)) for _ in range(200)]
    rows += [("lower", 1, rng.normal(-3, 1)) for _ in range(200)]
    clips = pd.DataFrame(rows, columns=["generator", "label", "score"])
    clips = clips.assign(clip_id=clips.index.astype(str), track_id=clips.index.astype(str),
                         group_id=clips.index.astype(str))  # fmt: skip
    result = metrics_for(clips, 0.0, n_boot=10, seed=0)
    assert result["higher/eer"] < 0.1 and result["lower/eer"] > 0.9
    assert result["lower/eer_best_direction"] == pytest.approx(1 - result["lower/eer"], abs=0.01)
    assert result["generator_mean_eer"] == pytest.approx(0.5, abs=0.05)
    assert result["generator_mean_eer_best_direction"] < 0.1


def band_energy(x: np.ndarray, low_hz: float, high_hz: float) -> float:
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / 16000)
    return float(spectrum[(freqs >= low_hz) & (freqs < high_hz)].sum())


def test_nolowpass_set_keeps_the_top_band(cache, tmp_path):
    spec = OmegaConf.create({"transform": "nolowpass", "sources": ["musiccaps"],
                             "splits": [str(Path(cache.splits.dir) / "fmc_test.csv")]})  # fmt: skip
    cfg = OmegaConf.merge(cache, {"perturbed_dir": str(tmp_path)})
    counts = perturb("open", spec, cfg, workers=2)
    assert counts["musiccaps"] > 0
    split = Path(cache.splits.dir) / "fmc_test.csv"
    before = ClipDataset(split, cache.processed_dir, ["musiccaps"])
    after = ClipDataset(split, cache.processed_dir, ["musiccaps"],
                        source_dirs={"musiccaps": tmp_path / "open"})  # fmt: skip
    a, b = before[0][0].numpy(), after[0][0].numpy()
    assert band_energy(b, 7500, 8000) > 1000 * band_energy(a, 7500, 8000)
    assert np.corrcoef(a, b)[0, 1] > 0.9  # the rest is the same conversion


def test_resampling_via_44k_shapes_the_top_band_like_a_real_clip(cache, tmp_path):
    split = str(Path(cache.splits.dir) / "fmc_test.csv")
    cfg = OmegaConf.merge(cache, {"perturbed_dir": str(tmp_path)})
    for name, via in (("direct", None), ("via", 44100)):
        spec = {"transform": "nolowpass", "sources": ["fakemusiccaps"], "splits": [split]}
        perturb(name, OmegaConf.create(spec | ({"resample_via_hz": via} if via else {})), cfg,
                workers=2)  # fmt: skip
    direct, via = (ClipDataset(split, cache.processed_dir, ["fakemusiccaps"],
                               source_dirs={"fakemusiccaps": tmp_path / n})[0][0].numpy()
                   for n in ("direct", "via"))  # fmt: skip
    assert np.corrcoef(direct, via)[0, 1] > 0.99  # the music is the same
    # soxr's downsampling filter removes the last few hundred Hz below Nyquist
    assert band_energy(via, 7900, 8000) < 0.01 * band_energy(direct, 7900, 8000)
    with pytest.raises(ValueError, match="only for the nolowpass"):
        perturb("bad", OmegaConf.create({"transform": "codec", "codecs": ["aac"], "bitrate": "128k",
                                         "resample_via_hz": 44100, "sources": ["fakemusiccaps"],
                                         "splits": [split]}), cfg)  # fmt: skip
