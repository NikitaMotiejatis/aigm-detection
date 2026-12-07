"""Audio manipulations of the robustness test (E5) and the band removal of E6, applied to one
mono clip.

An effect is a dict from `configs/perturbations.yaml` with a `kind` and its parameters. Every
effect is deterministic: the effects of pedalboard and the codecs (ffmpeg `-bitexact`) are
deterministic by themselves, and the noise is drawn from a generator seeded by the clip id.
The result has the rate of the input but may differ in length (time stretch); the caller crops
or pads it to the clip length.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pedalboard
from scipy import signal

from aigm.audio.codecs import roundtrip
from aigm.audio.resample import resample, to_mono

KINDS = ("pitch_shift", "time_stretch", "low_shelf", "high_shelf", "lowpass", "reverb",
         "noise", "codec", "bandstop")  # fmt: skip
BANDSTOP_ORDER = 8  # Butterworth, applied forward and backward: zero phase, 16th order in effect


def clip_seed(seed: int, clip_id: str) -> int:
    """A 64-bit seed from a clip id: independent of order and worker count."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{clip_id}".encode()).digest()[:8], "big")


def white_noise(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """Add Gaussian white noise at `snr_db` below the clip's mean power (silence stays silent)."""
    power = float(np.mean(x**2))
    noise = np.random.default_rng(seed).standard_normal(len(x))
    return x + noise * np.sqrt(power / 10 ** (snr_db / 10))


def bandstop(x: np.ndarray, rate: int, low_hz: float, high_hz: float | None) -> np.ndarray:
    """Remove `low_hz`-`high_hz` (E6 step 7). `low_hz` 0 is a high-pass at `high_hz`, `high_hz`
    None a low-pass at `low_hz`."""
    if low_hz <= 0 and high_hz is None:
        raise ValueError("bandstop needs low_hz > 0 or high_hz")
    if low_hz <= 0:
        sos = signal.butter(BANDSTOP_ORDER, high_hz, "highpass", fs=rate, output="sos")
    elif high_hz is None:
        sos = signal.butter(BANDSTOP_ORDER, low_hz, "lowpass", fs=rate, output="sos")
    else:
        sos = signal.butter(BANDSTOP_ORDER, [low_hz, high_hz], "bandstop", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, x)


def apply_effect(x: np.ndarray, rate: int, effect: dict, clip_id: str,
                 quality: str = "VHQ") -> np.ndarray:  # fmt: skip
    """Apply `effect` to the mono float clip `x` at `rate`; returns float64 at `rate`."""
    kind = effect["kind"]
    if kind == "noise":
        return white_noise(x, float(effect["snr_db"]), clip_seed(int(effect.get("seed", 0)),
                                                                 clip_id))  # fmt: skip
    if kind == "bandstop":
        high = effect.get("high_hz")
        return bandstop(x, rate, float(effect["low_hz"]), None if high is None else float(high))
    if kind == "codec":
        data, codec_rate = roundtrip(x, rate, effect["codec"], str(effect["bitrate"]), quality)
        return resample(to_mono(data), codec_rate, rate, quality)
    y = x.astype(np.float32)
    if kind == "time_stretch":  # `factor` is the speed: 1.1 plays 10 % faster, shorter
        out = pedalboard.time_stretch(y, rate, stretch_factor=float(effect["factor"]))
        return np.asarray(out, dtype=np.float64).reshape(-1)
    if kind == "pitch_shift":
        board = pedalboard.PitchShift(semitones=float(effect["semitones"]))
    elif kind == "low_shelf":
        board = pedalboard.LowShelfFilter(cutoff_frequency_hz=float(effect["cutoff_hz"]),
                                          gain_db=float(effect["gain_db"]))  # fmt: skip
    elif kind == "high_shelf":
        board = pedalboard.HighShelfFilter(cutoff_frequency_hz=float(effect["cutoff_hz"]),
                                           gain_db=float(effect["gain_db"]))  # fmt: skip
    elif kind == "lowpass":
        board = pedalboard.LowpassFilter(cutoff_frequency_hz=float(effect["cutoff_hz"]))
    elif kind == "reverb":
        board = pedalboard.Reverb(**{k: float(v) for k, v in effect.items() if k != "kind"})
    else:
        raise ValueError(f"unknown effect '{kind}', expected one of {list(KINDS)}")
    return np.asarray(board(y, rate), dtype=np.float64).reshape(-1)
