"""E7 codec control: codec round trip, perturbed sets, relabelling, flip rates."""

import shutil
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from aigm.audio.codecs import roundtrip
from aigm.cli import main
from aigm.data.cache import open_array, write_manifest
from aigm.data.dataset import ClipDataset
from aigm.data.perturb import choose_codec, perturb
from aigm.evaluate import flip_rates
from aigm.train import data_paths, resolve_sources

from .conftest import tone

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("codec", "rate"), [("aac", 44100), ("opus", 48000)])
def test_roundtrip_keeps_length_and_signal(codec, rate):
    x = tone(10, 16000, seed=3)
    out, out_rate = roundtrip(x, 16000, codec, "128k")
    assert out_rate == rate and out.shape[1] == 1
    assert abs(len(out) - 10 * rate) < 0.01 * rate  # encoder delay is removed by the container
    back = np.interp(np.arange(160000) / 16000, np.arange(len(out)) / rate, out[:, 0])
    assert np.corrcoef(back[1000:-1000], x[1000:-1000])[0, 1] > 0.95
    assert not np.array_equal(back, x)


def test_choose_codec_is_stable_and_uses_both():
    picks = [choose_codec(["aac", "opus"], 0, f"t{i}") for i in range(200)]
    assert picks == [choose_codec(["aac", "opus"], 0, f"t{i}") for i in range(200)]
    assert 60 < picks.count("aac") < 140
    assert choose_codec(["aac"], 0, "x") == "aac"


@pytest.fixture(scope="module")
def codec_set(cache, tmp_path_factory):
    cfg = OmegaConf.merge(cache, {"perturbed_dir": str(tmp_path_factory.mktemp("perturbed"))})
    split = str(Path(cache.splits.dir) / "fmc_train.csv")
    spec = OmegaConf.create({"transform": "codec", "codecs": ["aac", "opus"], "seed": 0,
                             "bitrate": "128k", "sources": ["fakemusiccaps", "musiccaps"],
                             "splits": [split]})  # fmt: skip
    counts = perturb("mixed", spec, cfg, workers=2)
    return cfg, spec, counts


def test_perturbed_set_matches_the_split(codec_set):
    cfg, _, counts = codec_set
    folder = Path(cfg.perturbed_dir) / "mixed"
    split = pd.read_csv(Path(cfg.splits.dir) / "fmc_train.csv")
    assert counts == split["source"].value_counts().to_dict()
    assert (folder / "CACHE.sha256").exists()
    index = pd.read_csv(folder / "fakemusiccaps.index.csv")
    assert set(index["codec"]) == {"aac", "opus"}

    original = ClipDataset(Path(cfg.splits.dir) / "fmc_train.csv", cfg.processed_dir)
    perturbed = ClipDataset(Path(cfg.splits.dir) / "fmc_train.csv", cfg.processed_dir,
                            source_dirs={s: folder for s in counts})  # fmt: skip
    assert list(original.table["clip_id"]) == list(perturbed.table["clip_id"])
    a, b = original[0][0].numpy(), perturbed[0][0].numpy()
    assert not np.array_equal(a, b) and np.corrcoef(a, b)[0, 1] > 0.9


def test_perturbation_is_bit_identical_and_refuses_to_overwrite(codec_set, tmp_path):
    cfg, spec, _ = codec_set
    with pytest.raises(FileExistsError):
        perturb("mixed", spec, cfg, workers=2)
    again = OmegaConf.merge(cfg, {"perturbed_dir": str(tmp_path)})
    perturb("mixed", spec, again, workers=2)
    def data_lines(folder: Path) -> list[str]:  # meta.json holds the creation time
        lines = (folder / "CACHE.sha256").read_text().splitlines()
        return [line for line in lines if not line.endswith(".meta.json")]

    assert data_lines(tmp_path / "mixed") == data_lines(Path(cfg.perturbed_dir) / "mixed")


def test_resolve_sources(codec_set, monkeypatch):
    cfg, _, _ = codec_set
    monkeypatch.setenv("PERTURBED_DIR", cfg.perturbed_dir)
    manifest = Path(cfg.processed_dir).parent / "CACHE.sha256"
    write_manifest(Path(cfg.processed_dir), manifest)
    train_cfg = OmegaConf.create({"data": {"root": "."}, "processed_dir": cfg.processed_dir,
                                  "manifest": str(manifest)})  # fmt: skip
    paths = data_paths(train_cfg)
    sources = ["fakemusiccaps", "musiccaps"]
    none, plain = resolve_sources(paths, sources)
    dirs, mixed = resolve_sources(paths, sources, {"fakemusiccaps": "mixed"})
    assert none == {} and dirs == {"fakemusiccaps": Path(cfg.perturbed_dir) / "mixed"}
    assert plain != mixed
    with pytest.raises(FileNotFoundError, match="aigm perturb missing"):
        resolve_sources(paths, sources, {"fakemusiccaps": "missing"})
    with pytest.raises(ValueError, match="not read"):
        resolve_sources(paths, sources, {"echoes": "mixed"})


def test_label_by_source(cache):
    splits = Path(cache.splits.dir)
    data = ClipDataset([splits / "fmc_train.csv", splits / "fma_train.csv"], cache.processed_dir,
                       sources=["musiccaps", "fma_small"],
                       label_by_source={"fma_small": 1})  # fmt: skip
    table = data.table
    assert set(table.loc[table["source"] == "fma_small", "label"]) == {1}
    assert set(table.loc[table["source"] == "musiccaps", "label"]) == {0}
    assert set(table.loc[table["label"] == 1, "generator"]) == {"fma_small"}


def test_flip_rates():
    base = pd.DataFrame({"track_id": ["a", "b", "c", "d"], "group_id": ["a", "b", "c", "d"],
                         "generator": ["g", "g", "real", "real"], "label": [1, 1, 0, 0],
                         "score": [2.0, 3.0, -1.0, -2.0]})  # fmt: skip
    after = base.assign(score=[-1.0, 3.0, 1.0, -2.0])
    result = flip_rates(base, after, threshold=0.0)
    assert result["flip_rate_generated"] == 0.5 and result["flip_rate_real"] == 0.5
    assert result["g/flip_rate"] == 0.5 and result["score_shift_generated"] == -1.5
    with pytest.raises(ValueError):
        flip_rates(base.iloc[:2], after, 0.0)


def test_eval_on_a_perturbed_testset_with_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("AIGM_GIT_COMMIT", "0" * 40)  # `--runs-of` takes clean runs only
    monkeypatch.setenv("AIGM_GIT_DIRTY", "false")
    mlflow.set_tracking_uri(uri)
    assert main(["train", "--config", str(REPO / "configs" / "smoke.yaml")]) == 0

    root = tmp_path / "outputs" / "smoke-data"
    folder = root / "perturbed" / "quiet"  # a stand-in perturbed set: every clip at half level
    folder.mkdir(parents=True)
    for suffix in ("index.csv", "meta.json"):
        shutil.copy(root / "processed" / f"synthetic.{suffix}", folder)
    (open_array(root / "processed", "synthetic") // 2).tofile(folder / "synthetic.i16")
    write_manifest(folder, folder / "CACHE.sha256")
    testsets = OmegaConf.load(REPO / "configs" / "testsets.yaml")
    testsets["smoke_test_quiet"] = {"splits": ["splits/test.csv"], "sources": ["synthetic"],
                                    "perturbation": {"synthetic": "quiet"},
                                    "baseline": "smoke_test"}  # fmt: skip
    OmegaConf.save(testsets, tmp_path / "testsets.yaml")

    assert main(["eval", "--runs-of", "smoke", "--testset", "smoke_test", "--testset",
                 "smoke_test_quiet", "--testsets", str(tmp_path / "testsets.yaml"),
                 "--log-experiment", "e7_smoke"]) == 0  # fmt: skip
    runs = mlflow.search_runs(experiment_names=["e7_smoke"], output_format="list")
    by_set = {r.data.tags["testset"]: r for r in runs}
    assert set(by_set) == {"smoke_test", "smoke_test_quiet"}
    quiet = by_set["smoke_test_quiet"]
    assert quiet.data.tags["baseline_testset"] == "smoke_test"
    assert quiet.data.tags["cache_sha256"] != by_set["smoke_test"].data.tags["cache_sha256"]
    assert "flip_rate_generated" in quiet.data.metrics and "flip_rate_real" in quiet.data.metrics
