"""Lossy codec round trip: encode with ffmpeg, decode again (E7 codec control, E5).

Every codec runs at its native rate (AAC 44.1 kHz, as YouTube's itag 140; Opus only exists at
48 kHz, as YouTube's itag 251). The input is resampled to that rate with soxr first. The decoded
result is quantised to 16 bit, as yt-dlp stored the real MusicCaps clips.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from aigm.audio.io import DecodeError, decode, ffmpeg_exe
from aigm.audio.resample import resample

CODECS: dict[str, dict] = {
    "aac": {"rate": 44100, "suffix": ".m4a", "args": ["-c:a", "aac"]},
    "opus": {"rate": 48000, "suffix": ".opus", "args": ["-c:a", "libopus"]},
    "mp3": {"rate": 44100, "suffix": ".mp3", "args": ["-c:a", "libmp3lame"]},
}


def roundtrip(
    data: np.ndarray, rate: int, codec: str, bitrate: str, quality: str = "VHQ"
) -> tuple[np.ndarray, int]:
    """[frames, channels] float at `rate` -> (decoded [frames, channels] float32, codec rate)."""
    if codec not in CODECS:
        raise ValueError(f"unknown codec '{codec}', expected one of {sorted(CODECS)}")
    spec = CODECS[codec]
    x = np.asarray(data, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if rate != spec["rate"]:
        x = resample(x, rate, spec["rate"], quality)
    with tempfile.TemporaryDirectory() as tmp:
        source, encoded = Path(tmp) / "in.wav", Path(tmp) / f"enc{spec['suffix']}"
        sf.write(source, x.astype(np.float32), spec["rate"], subtype="FLOAT")
        cmd = [
            ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-i", str(source),
            "-map_metadata", "-1", "-bitexact", "-threads", "1",
            *spec["args"], "-b:a", bitrate, str(encoded),
        ]  # fmt: skip
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            message = proc.stderr.decode(errors="replace").strip().splitlines()
            reason = message[-1] if message else f"exit code {proc.returncode}"
            raise DecodeError(f"{codec} encoder failed: {reason}")
        out, out_rate = decode(encoded)
    out = np.clip(np.round(out.astype(np.float64) * 32768.0), -32768, 32767) / 32768.0
    return out.astype(np.float32), out_rate
