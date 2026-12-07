"""E6: case selection, attribution methods, deletion test, statistics, band removal, pipeline."""

import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from aigm import tracking
from aigm.audio.effects import apply_effect
from aigm.cli import main
from aigm.config import load_config
from aigm.models import build_model
from aigm.xai.aggregate import (
    band_shares,
    compare,
    holm,
    paired,
    row_frequencies,
    time_shares,
)
from aigm.xai.attribute import (
    METHODS,
    ScoreHead,
    Settings,
    attribute_cases,
    deletion_curves,
    integrated_gradients,
    occlusion,
    occlusion_masks,
    spans,
)
from aigm.xai.select import allocate, number_cases, select_group

REPO = Path(__file__).resolve().parents[1]
CFG = OmegaConf.load(REPO / "configs" / "e6_attribution.yaml")
TESTSETS = OmegaConf.load(REPO / "configs" / "testsets.yaml")
PERTURBATIONS = OmegaConf.load(REPO / "configs" / "perturbations.yaml")


# ------------------------------------------------------------------------------------ selection


def clips(n_per_gen: int = 10, windows: int = 1, seed: int = 0) -> pd.DataFrame:
    """Scores of real and two generators; every third generated track and every fifth real one
    is decided wrongly at threshold 0."""
    rows = []
    for gen, label in (("real", 0), ("g1", 1), ("g2", 1)):
        for t in range(n_per_gen):
            wrong = (t % 3 == 0) if label else (t % 5 == 0)
            score = (1.0 if label else -1.0) * (-1 if wrong else 1)
            for w in range(windows):
                rows.append({"clip_id": f"{gen}{t}w{w}", "track_id": f"{gen}{t}",
                             "group_id": f"{gen}{t}", "generator": gen, "variant": "",
                             "label": label, "score": score + 0.01 * w,
                             "source": "musiccaps" if label == 0 else "fakemusiccaps",
                             "perturbation": ""})  # fmt: skip
    return pd.DataFrame(rows)


def test_allocate_is_proportional_and_capped():
    assert allocate({"a": 3, "b": 1}, 10) == {"a": 3, "b": 1}
    q = allocate({"a": 30, "b": 10, "c": 1}, 8)
    assert sum(q.values()) == 8 and q["a"] == 6 and q["b"] == 2


@pytest.mark.parametrize("kind", ["generated_as_real", "real_as_generated"])
def test_failures_and_controls_are_matched(kind):
    spec = OmegaConf.create({"kind": kind, "testset": "t", "testsets": ["t"]})
    cases = select_group("G", spec, {"t": clips(windows=3)}, 0.0, None, 200, seed=0)
    f, c = cases[cases["role"] == "failure"], cases[cases["role"] == "control"]
    label = 1 if kind == "generated_as_real" else 0
    assert len(f) == len(c) > 0 and set(cases["label"]) == {label}
    assert ((f["track_score"] >= 0).astype(int) != f["label"]).all()
    assert ((c["track_score"] >= 0).astype(int) == c["label"]).all()
    assert f["generator"].value_counts().to_dict() == c["generator"].value_counts().to_dict()
    assert not cases["track_id"].duplicated().any()  # one window per track
    again = select_group("G", spec, {"t": clips(windows=3)}, 0.0, None, 200, seed=0)
    pd.testing.assert_frame_equal(cases, again)


def test_limit_and_unseen_generators():
    spec = OmegaConf.create({"kind": "unseen_generated", "testset": "t"})
    assert select_group("F1", spec, {"t": clips()}, 0.0, None, 200, 0).empty  # no E2 model
    cases = select_group("F1", spec, {"t": clips(30)}, 0.0, ["g1"], 4, 0)
    assert set(cases["generator"]) == {"g2"} and (cases["role"] == "failure").sum() == 4


def test_flip_cases_are_clean_and_perturbed_pairs():
    before = clips()
    after = before.assign(score=np.where(before["track_id"].isin(["g10", "g11", "g12", "real1"]),
                                         -before["score"], before["score"]),
                          perturbation="pert")  # fmt: skip
    spec = OmegaConf.create({"kind": "flip", "testset": "after"})
    cases = select_group("F3", spec, {"before": before, "after": after}, 0.0, None, 200, 0,
                         {"after": "before"})  # fmt: skip
    cases = number_cases([cases], "m")
    f = cases[cases["role"] == "failure"]
    assert sorted(f["track_id"].unique()) == ["g11", "g12", "real1"]  # g10 was wrong before
    for _, pair in cases.groupby("case_id"):
        assert sorted(pair["version"]) == ["clean", "perturbed"]
        assert pair["clip_id"].nunique() == 1
        assert set(pair["perturbation"]) == {"", "pert"}


def test_e6_configs_name_existing_testsets_and_sets():
    for spec in CFG.groups.values():
        for name in list(spec.testsets) if "testsets" in spec else [spec.testset]:
            assert name in TESTSETS, name
            if spec.kind == "flip":
                assert TESTSETS[name].baseline == "fmc_test"
    suite = OmegaConf.load(REPO / "configs" / "e6_bandstop.yaml")
    names = [n for n in PERTURBATIONS if n.startswith("e6_bandstop_")]
    assert list(suite.testsets) == names and len(names) == len(CFG.aggregate.bands_hz) - 1
    for name in names:
        assert TESTSETS[name].perturbation == name and TESTSETS[name].baseline == "fmc_test"
    runs = {str(m.run) for m in CFG.models.values() if "run" in m}
    assert runs == {m.removeprefix("run:") for m in suite.models if m.startswith("run:")}


# ---------------------------------------------------------------------------------- attribution


@pytest.fixture(scope="module")
def model():
    cfg = load_config(REPO / "configs" / "smoke.yaml")
    torch.manual_seed(0)
    return build_model(cfg, pretrained=False).eval()


def test_occlusion_of_everything_is_the_score_gap(model):
    head = ScoreHead(model.backbone).eval()
    x = torch.randn(2, 1, 224, 224)
    out = occlusion(head, x, [(0, 224, 0, 224)], 4)
    gap = (head(x) - head(torch.zeros_like(x))).detach()
    assert torch.allclose(out[:, 0, 0, 0], gap, atol=1e-5)
    assert torch.allclose(out, out[:, :, :1, :1].expand_as(out))


def test_occlusion_masks_cover_the_image():
    masks = occlusion_masks(224, (28, 23), (14, 11), 7, 10)
    assert len(masks["occ_band"]) == 32 and len(masks["occ_segment"]) == 10
    cover = np.zeros((224, 224))
    for r0, r1, c0, c1 in masks["occ_patch"]:
        cover[r0:r1, c0:c1] += 1
    assert cover.min() >= 1
    assert spans(224, 23, 11)[-1] == (201, 224)


def test_integrated_gradients_are_complete(model):
    head = ScoreHead(model.backbone).eval()
    x = torch.randn(3, 1, 224, 224)
    maps, steps, error = integrated_gradients(head, x, torch.zeros_like(x[:1]), 8, 64, 0.05, 8)
    gap = (head(x) - head(torch.zeros_like(x))).detach()
    sums = maps.sum(dim=(1, 2, 3))
    assert np.all(np.isin(steps, [8, 16, 32, 64]))
    ok = error <= 0.05
    assert torch.allclose(sums[ok], gap[ok], rtol=0.06, atol=1e-4)


def test_deletion_by_attribution_beats_random_for_occlusion(model):
    head = ScoreHead(model.backbone).eval()
    x = torch.randn(2, 1, 224, 224)
    maps = occlusion(head, x, occlusion_masks(224, (28, 28), (14, 14), 7, 10)["occ_patch"], 16)
    best = deletion_curves(head, x, maps, [0.1, 0.3], block=16)
    orders = torch.stack([torch.randperm(14 * 14) for _ in range(2)])
    random = deletion_curves(head, x, maps, [0.1, 0.3], block=16, orders=orders)
    assert best.shape == (2, 2) and best.mean() > random.mean()
    with pytest.raises(ValueError, match="tile"):
        deletion_curves(head, x, maps, [0.1], block=15)


def test_deletion_removes_whole_ranked_blocks(model):
    head = ScoreHead(model.backbone).eval()
    x = torch.randn(1, 1, 224, 224)
    maps = torch.zeros_like(x)
    maps[..., :16, :16] = 1  # one region carries all attribution
    removed = x.clone()
    removed[..., :16, :16] = 0
    drop = deletion_curves(head, x, maps, [1 / 196], block=16)[0, 0]
    expected = (head(x) - head(removed)).item()
    assert drop == pytest.approx(expected, abs=1e-5)


def test_vectorised_occlusion_equals_a_loop(model):
    head = ScoreHead(model.backbone).eval()
    x = torch.randn(2, 1, 224, 224)
    masks = [(0, 112, 0, 224), (56, 168, 0, 112), (0, 224, 100, 224)]
    out = occlusion(head, x, masks, batch_size=4)
    total, count = torch.zeros_like(x), torch.zeros_like(x)
    with torch.no_grad():
        for r0, r1, c0, c1 in masks:
            y = x.clone()
            y[..., r0:r1, c0:c1] = 0
            total[..., r0:r1, c0:c1] += (head(x) - head(y)).view(-1, 1, 1, 1)
            count[..., r0:r1, c0:c1] += 1
    assert torch.allclose(out, total / count.clamp_min(1), atol=1e-5)


def test_attribute_cases_outputs(model):
    n = 3
    cases = pd.DataFrame({"case_id": [0, 1, 1], "group": ["F2", "F3", "F3"],
                          "role": ["failure", "control", "control"],
                          "version": ["", "clean", "perturbed"], "generator": ["g", "g", "g"],
                          "clip_score": 0.0})  # fmt: skip
    t = np.arange(160_000) / 16000
    waves = np.stack([0.1 * np.sin(2 * np.pi * f * t) for f in (220, 440, 880)]).astype(np.float32)
    s = Settings(batch_size=2, forward_batch=16, ig_steps=4, ig_max_steps=8, patch=(56, 56),
                 patch_stride=(56, 56), band_rows=56, segments=2, deletion_fractions=(0.1, 0.5),
                 random_orders=1)
    r = attribute_cases(model, cases, waves, torch.zeros(1, 1, 224, 224), s,
                        torch.device("cpu"), {1})  # fmt: skip
    assert r.rows.shape == (n, len(METHODS), 224) and r.deletion.shape == (n, len(METHODS) + 1, 2)
    np.testing.assert_allclose(r.rows.sum(-1)[r.rows.sum(-1) > 0], 1, rtol=1e-4)
    assert {"score_now", "deletion_auc_random", "entropy_gradcam"} <= set(r.table.columns)
    assert sorted({k.rsplit("|", 1)[0] for k in r.examples}) == ["1|clean", "1|perturbed"]
    assert r.map_counts["F3|control|clean|g|ig_mean"] == 1
    assert (r.table["entropy_occ_patch"].between(0, 1)).all()


# ----------------------------------------------------------------------------------- statistics


def test_row_frequencies_span_the_mel_band():
    hz = row_frequencies()
    assert np.all(np.diff(hz) > 0) and 20 < hz[0] < 60 and 6800 < hz[-1] < 7000


def test_band_and_time_shares_sum_to_one():
    rows = np.random.default_rng(0).random((5, 224))
    rows /= rows.sum(1, keepdims=True)
    edges = list(CFG.aggregate.bands_hz)
    np.testing.assert_allclose(band_shares(rows, row_frequencies(), edges).sum(1), 1)
    np.testing.assert_allclose(time_shares(rows).sum(1), 1)


def test_holm():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_compare_and_paired_find_a_shift():
    rng = np.random.default_rng(0)
    n = 30
    table = pd.DataFrame({"group": "F3", "kind": "flip", "case_id": np.repeat(np.arange(2 * n), 2),
                          "role": np.repeat(["failure", "control"], 2 * n),
                          "version": np.tile(["clean", "perturbed"], 2 * n)})  # fmt: skip
    table["row_index"] = table.index
    low = rng.normal(0.2, 0.02, len(table))
    low[(table["role"] == "failure") & (table["version"] == "perturbed")] += 0.2
    feats = {"m": pd.DataFrame({"band x": low, "band y": rng.normal(0.5, 0.02, len(table))})}
    c = compare("model", table, feats, ["m"], 200, 0)
    hit = c[(c["version"] == "perturbed") & (c["feature"] == "band x")].iloc[0]
    assert hit["difference"] > 0.15 and hit["p_holm"] < 0.001 and hit["ci_low"] > 0
    p = paired("model", table, feats, ["m"], 200, 0)
    f = p[(p["role"] == "failure") & (p["feature"] == "band x")].iloc[0]
    k = p[(p["role"] == "control") & (p["feature"] == "band x")].iloc[0]
    assert f["p_holm"] < 0.001 < k["p_holm"] and (p["p_holm"] >= p["p"]).all()


def test_bandstop_removes_its_band_only():
    t = np.arange(32000) / 16000
    x = np.sin(2 * np.pi * 700 * t) + np.sin(2 * np.pi * 3000 * t)
    y = apply_effect(x, 16000, {"kind": "bandstop", "low_hz": 500, "high_hz": 1000}, "c")
    spec_x, spec_y = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(x), 1 / 16000)
    at = lambda s, f: s[np.argmin(np.abs(freqs - f))]  # noqa: E731
    assert at(spec_y, 700) < 1e-3 * at(spec_x, 700)
    assert at(spec_y, 3000) == pytest.approx(at(spec_x, 3000), rel=0.01)
    low = apply_effect(x, 16000, {"kind": "bandstop", "low_hz": 0, "high_hz": 1000}, "c")
    assert at(np.abs(np.fft.rfft(low)), 700) < 0.01 * at(spec_x, 700)


# ------------------------------------------------------------------------------------- pipeline


def test_attribute_and_aggregate_end_to_end(tmp_path, monkeypatch):
    """Smoke model, stored scores with wrong decisions, `aigm xai attribute` and `aggregate`."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("AIGM_GIT_COMMIT", "abc123")
    monkeypatch.setenv("AIGM_GIT_DIRTY", "false")
    mlflow.set_tracking_uri(uri)
    assert main(["train", "--config", str(REPO / "configs" / "smoke.yaml")]) == 0
    run_id = mlflow.search_runs(experiment_names=["smoke"], output_format="list")[0].info.run_id
    threshold = torch.load(tracking.run_checkpoint(run_id), weights_only=True)["val_threshold"]

    split = pd.read_csv(tmp_path / "outputs/smoke-data/splits/test.csv", dtype={"clip_id": str})
    wrong = np.arange(len(split)) % 3 == 0  # a third of the clips decided wrongly
    sign = np.where(split["label"] == 1, 1.0, -1.0) * np.where(wrong, -1, 1)
    scores = split.assign(track_id=split["clip_id"], variant="", score=threshold + sign)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "smoke_test.csv"
        scores[["clip_id", "track_id", "group_id", "generator", "variant", "label",
                "score"]].to_csv(path, index=False)  # fmt: skip
        tags = {"kind": "eval", "eval_of": run_id, "testset": "smoke_test", "dirty": "false"}
        tracking.write_outbox("smoke", "eval", tags, {"val_threshold": threshold}, {},
                              {"scores": path})  # fmt: skip
    assert tracking.sync() == (1, 0)

    cfg = OmegaConf.merge(CFG, {
        "experiment": "e6_smoke", "models": {"smoke": {"run": run_id}}, "examples_per_group": 1,
        "attribution": {"batch_size": 4, "ig_steps": 4, "ig_max_steps": 8,
                        "mean_spectrogram_clips": 4, "patch": [56, 56], "patch_stride": [56, 56],
                        "band_rows": 56, "segments": 2, "deletion_fractions": [0.1, 0.5],
                        "random_orders": 1},
        "aggregate": {"n_boot": 20, "bandstop_experiment": "none"},
    })  # fmt: skip
    cfg.models = {"smoke": {"run": run_id}}
    cfg.groups = {"F2": {"kind": "generated_as_real", "testset": "smoke_test"},
                  "F4": {"kind": "real_as_generated", "testsets": ["smoke_test"]}}
    file = tmp_path / "e6.yaml"
    OmegaConf.save(cfg, file)
    testsets = str(REPO / "configs" / "testsets.yaml")
    assert main(["xai", "select", "--config", str(file), "--testsets", testsets,
                 "--out", str(tmp_path / "sel")]) == 0  # fmt: skip
    selected = pd.read_csv(tmp_path / "sel" / "cases_smoke.csv")
    assert set(selected["group"]) == {"F2", "F4"} and (selected["role"] == "failure").sum() == 4

    assert main(["xai", "attribute", "--config", str(file), "--testsets", testsets]) == 0
    runs = mlflow.search_runs(experiment_names=["e6_smoke"], output_format="list")
    assert len(runs) == 1 and runs[0].data.tags["kind"] == "attribution"
    assert runs[0].data.metrics["cases"] == 8 and "ig_mean/passes" in runs[0].data.metrics

    assert main(["xai", "aggregate", "--config", str(file), "--out", str(tmp_path / "agg")]) == 0
    faith = pd.read_csv(tmp_path / "agg" / "faithfulness.csv")
    assert sorted(faith["method"]) == sorted(METHODS)
    assert (tmp_path / "agg" / "figures" / "deletion_smoke.pdf").exists()
    assert (tmp_path / "agg" / "profiles.csv").exists()
    kinds = {r.data.tags["kind"] for r in
             mlflow.search_runs(experiment_names=["e6_smoke"], output_format="list")}
    assert kinds == {"attribution", "aggregate"}


def test_suite_accepts_training_runs(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("aigm.evaluate.evaluate_run",
                        lambda run_id, testset, *a, **k: calls.append((run_id, a[2])) or {})
    monkeypatch.setattr("aigm.tracking.pull", lambda: [])
    suite = tmp_path / "suite.yaml"
    OmegaConf.save({"experiment": "x", "models": ["run:abc"], "testsets": ["t"]}, suite)
    assert main(["eval", "--suite", str(suite)]) == 0
    assert calls == [("abc", None)]
