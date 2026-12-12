"""E4 Echoes: group breakdowns, the musicgen MP3 set, evaluation suites of registry models."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from aigm.cli import main
from aigm.data.dataset import ClipDataset
from aigm.data.perturb import perturb
from aigm.evaluate import group_metrics, metrics_for

REPO = Path(__file__).resolve().parents[1]

GROUPS = OmegaConf.create({"format": {"mp3": ["suno", "udio"], "wav": ["musicgen"]},
                           "type": "variant"})  # fmt: skip


def tracks(with_real: bool = True) -> pd.DataFrame:
    rows = [("a", "suno", "TTA", 1, 0.9), ("b", "udio", "TTA", 1, 0.2),
            ("c", "musicgen", "ATA", 1, 0.8), ("d", "musicgen", "TTA", 1, 0.7)]  # fmt: skip
    if with_real:
        rows += [("r1", "real", "", 0, 0.1), ("r2", "real", "", 0, 0.6)]
    return pd.DataFrame(rows, columns=["track_id", "generator", "variant", "label", "score"])


def test_group_metrics_against_real_tracks():
    result = group_metrics(tracks(), 0.5, GROUPS)
    assert result["format/mp3/tpr"] == 0.5 and result["format/wav/tpr"] == 1.0
    assert result["type/TTA/tpr"] == pytest.approx(2 / 3) and result["type/ATA/tpr"] == 1.0
    assert result["format/wav/auc"] == 1.0 and result["format/wav/eer"] == 0.0
    assert result["format/mp3/auc"] == 0.75


def test_group_metrics_without_real_class_gives_tpr_only():
    result = group_metrics(tracks(with_real=False), 0.5, GROUPS)
    assert result["format/mp3/tpr"] == 0.5
    assert np.isnan(result["format/mp3/eer"]) and np.isnan(result["format/mp3/auc"])


def test_group_metrics_refuses_unplaced_generator():
    with pytest.raises(ValueError, match="udio"):
        group_metrics(tracks(), 0.5, {"format": {"mp3": ["suno"], "wav": ["musicgen"]}})


def test_metrics_for_averages_windows_and_keeps_variant():
    clips = tracks().assign(group_id=lambda t: t["track_id"], clip_id=lambda t: t["track_id"])
    clips = pd.concat([clips, clips.assign(score=clips["score"] - 0.1)])  # two windows per track
    result = metrics_for(clips, 0.5, n_boot=20, seed=0, groups=GROUPS)
    assert result["type/ATA/tpr"] == 1.0 and result["type/TTA/tpr"] == pytest.approx(2 / 3)
    assert "suno/tpr" in result and "format/wav/eer" in result


@pytest.mark.skipif(not (REPO / "splits" / "echoes_test.csv").exists(),
                    reason="split files are not in git; run `aigm make-splits`")
def test_echoes_testsets_place_every_generator():
    testsets = OmegaConf.load(REPO / "configs" / "testsets.yaml")
    split = pd.read_csv(REPO / "splits" / "echoes_test.csv")
    generators = set(split["generator"])
    for name in ("echoes", "echoes_vs_musiccaps", "echoes_vs_fma"):
        for breakdown, spec in testsets[name].groups.items():
            if isinstance(spec, str):
                continue
            placed = [g for members in spec.values() for g in members]
            assert sorted(placed) == sorted(generators), (name, breakdown)


def test_musicgen_mp3_set_holds_musicgen_only(cache, tmp_path):
    cfg = OmegaConf.merge(cache, {"perturbed_dir": str(tmp_path)})
    split = Path(cache.splits.dir) / "echoes_test.csv"
    spec = OmegaConf.create({"transform": "codec", "codecs": ["mp3"], "bitrate": "128k",
                             "splits": [str(split)], "sources": ["echoes"],
                             "generators": ["musicgen"]})  # fmt: skip
    counts = perturb("mp3", spec, cfg, workers=1)
    index = pd.read_csv(tmp_path / "mp3" / "echoes.index.csv")
    assert set(index["generator"]) == {"musicgen"} and set(index["codec"]) == {"mp3"}
    assert counts == {"echoes": len(index)}

    kwargs = {"sources": ["echoes"], "generators": ["musicgen"]}
    wav = ClipDataset(split, cache.processed_dir, **kwargs)
    mp3 = ClipDataset(split, cache.processed_dir, source_dirs={"echoes": tmp_path / "mp3"},
                      **kwargs)  # fmt: skip
    assert list(wav.table["clip_id"]) == list(mp3.table["clip_id"])
    assert set(wav.table["variant"]) == {"ATA"}
    a, b = wav[0][0].numpy(), mp3[0][0].numpy()
    assert not np.array_equal(a, b) and np.corrcoef(a, b)[0, 1] > 0.9


def test_suite_evaluates_registry_models_and_skips_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("AIGM_GIT_COMMIT", "abc123")
    monkeypatch.setenv("AIGM_GIT_DIRTY", "false")
    mlflow.set_tracking_uri(uri)
    assert main(["train", "--config", str(REPO / "configs" / "smoke.yaml")]) == 0
    assert main(["register", "smoke", "--suffix", "test"]) == 0
    suite = tmp_path / "suite.yaml"
    OmegaConf.save({"experiment": "e4_smoke", "models": ["smallcnn-test", "nothere-test"],
                    "testsets": ["smoke_val", "smoke_test"]}, suite)  # fmt: skip

    testsets = str(REPO / "configs" / "testsets.yaml")
    assert main(["eval", "--suite", str(suite), "--testsets", testsets]) == 1  # one missing
    runs = mlflow.search_runs(experiment_names=["e4_smoke"], output_format="list")
    assert sorted(r.data.tags["testset"] for r in runs) == ["smoke_test", "smoke_val"]
    assert {r.data.tags["registry_model"] for r in runs} == {"smallcnn-test"}
