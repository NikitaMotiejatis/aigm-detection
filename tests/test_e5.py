"""E5 robustness: the effects, the `effect` transform from the cache, configs and flip output."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from aigm.audio.effects import apply_effect
from aigm.cli import main
from aigm.data.cache import open_array, read_index, write_manifest
from aigm.data.perturb import perturb
from aigm.evaluate import flip_rates, flip_table
from aigm.train import data_paths, resolve_sources

REPO = Path(__file__).resolve().parents[1]
SPECS = OmegaConf.load(REPO / "configs" / "perturbations.yaml")
TESTSETS = OmegaConf.load(REPO / "configs" / "testsets.yaml")
RATE = 16000


def sine(hz: float, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return 0.3 * np.sin(2 * np.pi * hz * t)


def peak_hz(x: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / RATE)[np.argmax(spectrum)])


def band_level(x: np.ndarray, hz: float) -> float:
    """Level of `x` in a 100 Hz band around `hz`, relative to the whole clip."""
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / RATE)
    return float(spectrum[np.abs(freqs - hz) < 50].sum() / spectrum.sum())


def test_pitch_shift_moves_the_tone():
    up = apply_effect(sine(440), RATE, {"kind": "pitch_shift", "semitones": 2}, "c")
    assert peak_hz(up[RATE // 2 :]) == pytest.approx(440 * 2 ** (2 / 12), abs=5)


@pytest.mark.parametrize("factor", [0.8, 1.2])
def test_time_stretch_changes_length_not_pitch(factor):
    out = apply_effect(sine(440), RATE, {"kind": "time_stretch", "factor": factor}, "c")
    assert len(out) == pytest.approx(2 * RATE / factor, rel=0.02)
    assert peak_hz(out) == pytest.approx(440, abs=5)


def test_equalisers_change_their_band():
    mix = sine(100) + sine(6000)
    low = apply_effect(mix, RATE, {"kind": "low_shelf", "cutoff_hz": 200, "gain_db": 6}, "c")
    high = apply_effect(mix, RATE, {"kind": "high_shelf", "cutoff_hz": 4000, "gain_db": -6}, "c")
    cut = apply_effect(mix, RATE, {"kind": "lowpass", "cutoff_hz": 4000}, "c")
    assert band_level(low, 100) > band_level(mix, 100)
    assert band_level(high, 6000) < band_level(mix, 6000)
    assert band_level(cut, 6000) < band_level(mix, 6000)


def test_reverb_adds_a_tail():
    burst = np.zeros(RATE)
    burst[:800] = sine(440)[:800]
    spec = dict(SPECS.e5_reverb_hall.effect)
    out = apply_effect(burst, RATE, spec, "c")
    assert np.sqrt(np.mean(out[RATE // 2 :] ** 2)) > 1e-3 > np.abs(burst[RATE // 2 :]).max()


def test_noise_has_the_snr_and_depends_on_the_clip_id():
    x = sine(440, 10)
    spec = {"kind": "noise", "snr_db": 20, "seed": 0}
    a, b = apply_effect(x, RATE, spec, "clip-1"), apply_effect(x, RATE, spec, "clip-2")
    snr = 10 * np.log10(np.mean(x**2) / np.mean((a - x) ** 2))
    assert snr == pytest.approx(20, abs=0.2)
    assert np.array_equal(a, apply_effect(x, RATE, spec, "clip-1"))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("codec", ["mp3", "aac", "opus"])
def test_codecs_at_64k_keep_rate_and_tone(codec):
    x = sine(440)
    out = apply_effect(x, RATE, {"kind": "codec", "codec": codec, "bitrate": "64k"}, "c")
    assert abs(len(out) - len(x)) < 0.1 * RATE
    assert peak_hz(out) == pytest.approx(440, abs=5)


def test_unknown_effect_is_refused(cache, tmp_path):
    cfg = OmegaConf.merge(cache, {"perturbed_dir": str(tmp_path)})
    spec = OmegaConf.merge(SPECS.e5_pitch_up1, {"effect": {"kind": "flanger"}})
    with pytest.raises(ValueError, match="flanger"):
        perturb("bad", spec, cfg, workers=1)


@pytest.fixture(scope="module")
def built(cache, tmp_path_factory):
    """Two E5 sets built from the cache by the CLI, as on machine B (no raw files needed)."""
    out = tmp_path_factory.mktemp("perturbed")
    split = str(Path(cache.splits.dir) / "fmc_test.csv")
    specs = {name: OmegaConf.merge(SPECS[name], {"splits": [split]})
             for name in ("e5_noise_10db", "e5_stretch_120", "e5_mp3_64k")}  # fmt: skip
    specs["other"] = SPECS.codec_aac
    file = out / "perturbations.yaml"
    OmegaConf.save(specs, file)
    args = ["perturb", "e5_*", f"perturbed_dir={out}", f"processed_dir={cache.processed_dir}",
            f"raw_dir={out / 'no_raw_files'}", f"splits.dir={cache.splits.dir}",
            "--perturbations", str(file), "--workers", "2"]  # fmt: skip
    assert main(args) == 0
    return cache, out


def test_pattern_builds_only_matching_sets_without_raw_files(built):
    _, out = built
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == \
        ["e5_mp3_64k", "e5_noise_10db", "e5_stretch_120"]  # fmt: skip


def test_effect_sets_keep_clips_level_and_band(built):
    cfg, out = built
    split = pd.read_csv(Path(cfg.splits.dir) / "fmc_test.csv")
    for name in ("e5_noise_10db", "e5_stretch_120", "e5_mp3_64k"):
        for source in ("fakemusiccaps", "musiccaps"):
            index = read_index(out / name, source)
            assert list(index["clip_id"]) == \
                list(split.loc[split["source"] == source, "clip_id"].astype(str))  # fmt: skip
            cached = read_index(cfg.processed_dir, source).set_index("clip_id")
            before = open_array(cfg.processed_dir, source)[cached.loc[index["clip_id"], "row"]]
            after = open_array(out / name, source)[:]
            assert after.shape == before.shape and not np.array_equal(after, before)
            rms = lambda a: np.sqrt(np.mean((a / 32768.0) ** 2, axis=1))  # noqa: E731
            np.testing.assert_allclose(rms(after), rms(before), rtol=0.01)
            if name == "e5_stretch_120":  # 10 s / 1.2 of music, then silence
                assert np.abs(after[:, -RATE:]).max() == 0
    meta = (out / "e5_mp3_64k" / "musiccaps.meta.json").read_text()
    assert '"codec": "mp3"' in meta and '"pedalboard"' in meta


def test_noise_set_rebuilds_identically(built, tmp_path):
    cfg, out = built
    split = str(Path(cfg.splits.dir) / "fmc_test.csv")
    spec = OmegaConf.merge(SPECS.e5_noise_10db, {"splits": [split], "sources": ["musiccaps"]})
    perturb("again", spec, OmegaConf.merge(cfg, {"perturbed_dir": str(tmp_path)}), workers=1)
    assert np.array_equal(open_array(tmp_path / "again", "musiccaps")[:],
                          open_array(out / "e5_noise_10db", "musiccaps")[:])  # fmt: skip


def test_testset_perturbation_name_applies_to_every_source(built, monkeypatch, tmp_path):
    cfg, out = built
    monkeypatch.setenv("PERTURBED_DIR", str(out))
    manifest = tmp_path / "CACHE.sha256"
    write_manifest(Path(cfg.processed_dir), manifest)
    paths = data_paths(OmegaConf.create({"data": {"root": "."}, "manifest": str(manifest),
                                         "processed_dir": cfg.processed_dir}))  # fmt: skip
    sources = ["fakemusiccaps", "musiccaps"]
    dirs, by_name = resolve_sources(paths, sources, "e5_noise_10db")
    assert dirs == dict.fromkeys(sources, out / "e5_noise_10db")
    assert by_name == resolve_sources(paths, sources, dict.fromkeys(sources, "e5_noise_10db"))[1]


def test_e5_configs_are_consistent():
    suite = OmegaConf.load(REPO / "configs" / "e5_robustness.yaml")
    e5 = [n for n in SPECS if n.startswith("e5_")]
    assert len(e5) == 19
    assert list(suite.testsets) == ["fmc_test", *e5]
    for name in e5:
        assert SPECS[name].transform == "effect"
        assert list(SPECS[name].splits) == ["splits/fmc_test.csv"]
        entry = TESTSETS[name]
        assert entry.perturbation == name and entry.baseline == "fmc_test"
        assert list(entry.sources) == list(SPECS[name].sources) == ["fakemusiccaps", "musiccaps"]


def test_flip_rates_report_the_change_against_the_baseline():
    base = pd.DataFrame({"track_id": list("abcd"), "group_id": list("abcd"),
                         "generator": ["g", "g", "real", "real"], "label": [1, 1, 0, 0],
                         "score": [2.0, 3.0, -1.0, -2.0]})  # fmt: skip
    after = base.assign(score=[-1.0, 3.0, 1.0, -2.0])
    result = flip_rates(base, after, threshold=0.0)
    assert result["baseline_eer"] == 0.0 and result["eer_change"] == 0.5
    table = flip_table(base, after, 0.0)
    assert list(table.loc[table["flip"], "track_id"]) == ["a", "c"]
