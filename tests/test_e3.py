"""E3 MusicDET: the ported flow, zero-shot and class-conditional training, the E3 sweeps."""

from pathlib import Path

import mlflow
import pytest
import torch
from omegaconf import OmegaConf

from aigm.cli import main
from aigm.config import load_config
from aigm.models import build_model, is_flow, score
from aigm.models.musicdet import CROP, MusicDET

from .test_pipeline import load_submit

REPO = Path(__file__).resolve().parents[1]
E3 = ["e3_musicdet_zeroshot_musiccaps", "e3_musicdet_zeroshot_fma", "e3_musicdet_classcond"]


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
