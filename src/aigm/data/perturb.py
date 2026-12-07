"""Perturbed copies of cached clips (E7 codec control, E3 band diagnostic; E5 adds its own).

A perturbed set is a directory in the cache format, `<perturbed_dir>/<name>/`, holding one
`<source>.i16` / `.index.csv` / `.meta.json` per source and a `CACHE.sha256` written last.
Clip ids are those of the processed cache, so the committed split files select from it.

The codec transform starts from the raw file, not from the cached clip, so that a generated
clip goes the same way as a real one: codec round trip, then the conversion of `prepare`
(mono, 16 kHz, the common low-pass, RMS level, 16 bit), cut at the cached clip's offset.
The `nolowpass` transform is that conversion without codec and without the low-pass: the clips
as upstream MusicDET sees them, for the E3 diagnostic of what the 7-8 kHz band contributes. With
`resample_via_hz` the audio is first resampled to that rate, so that clips delivered at 16 kHz
take the same soxr path down to 16 kHz as the real clips (44.1 kHz).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from aigm.audio.codecs import roundtrip
from aigm.audio.io import decode, ffmpeg_version
from aigm.audio.resample import resample, to_mono
from aigm.data.cache import read_index, write_manifest
from aigm.data.prepare import _git_commit, clip_samples, finish_clip

MANIFEST_NAME = "CACHE.sha256"


def choose_codec(codecs: list[str], seed: int, track_id: str) -> str:
    """One codec per track, from a hash: independent of order, worker count and other tracks."""
    if len(codecs) == 1:
        return codecs[0]
    digest = hashlib.sha256(f"{seed}/{track_id}".encode()).digest()
    return codecs[int.from_bytes(digest[:8], "big") % len(codecs)]


def codec_clips(path: Path, offsets: list[float], codec: str | None, bitrate: str,
                audio: DictConfig, via_hz: int | None = None) -> np.ndarray:  # fmt: skip
    """Round trip one raw file through a codec (None: no codec), or first through a resampling
    to `via_hz`, and convert the clips at `offsets` (seconds)."""
    data, rate = decode(path)
    if via_hz:
        data = resample(to_mono(data), rate, via_hz, audio.resample_quality)[:, None]
        rate = via_hz
    if codec is not None:
        data, rate = roundtrip(data, rate, codec, bitrate, audio.resample_quality)
    x = resample(to_mono(data), rate, audio.sample_rate, audio.resample_quality)
    clip = clip_samples(audio)
    starts = [int(round(o * audio.sample_rate)) for o in offsets]
    return np.stack([finish_clip(x[s : s + clip], audio) for s in starts])


_worker: dict = {}


def _init_worker(raw: str, audio: dict, bitrate: str, via_hz: int | None = None) -> None:
    _worker.update(raw=Path(raw), audio=OmegaConf.create(audio), bitrate=bitrate, via_hz=via_hz)


def _job(item: tuple[str, list[float], str]) -> np.ndarray:
    path, offsets, codec = item
    return codec_clips(_worker["raw"] / path, offsets, codec, _worker["bitrate"], _worker["audio"],
                       _worker["via_hz"])  # fmt: skip


def selected_clips(processed: Path, source: str, split_files: list[Path]) -> pd.DataFrame:
    """Index rows of `source` that appear in the split files, in index order."""
    ids = pd.concat([pd.read_csv(f, dtype={"clip_id": str}, keep_default_na=False)
                     for f in split_files])  # fmt: skip
    ids = set(ids.loc[ids["source"] == source, "clip_id"])
    index = read_index(processed, source)
    return index[index["clip_id"].isin(ids)].reset_index(drop=True)


def perturb(name: str, spec: DictConfig, cfg: DictConfig, force: bool = False,
            workers: int | None = None) -> dict:  # fmt: skip
    """Build the perturbed set `name` described by `spec` (an entry of perturbations.yaml)."""
    if spec.transform not in ("codec", "nolowpass"):
        raise ValueError(f"unknown transform '{spec.transform}'")
    via_hz = spec.get("resample_via_hz")
    if via_hz and spec.transform != "nolowpass":
        raise ValueError("resample_via_hz is only for the nolowpass transform")
    raw, processed = Path(cfg.raw_dir), Path(cfg.processed_dir)
    target = Path(cfg.perturbed_dir) / name
    if target.exists():
        if not force:
            raise FileExistsError(f"{target} exists; pass --force to rebuild it")
        shutil.rmtree(target)
    partial = target.with_name(f".{name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)

    split_files = [Path(f) for f in spec.splits]
    audio = OmegaConf.to_container(cfg.audio, resolve=True)
    if spec.transform == "codec":
        codecs, seed, bitrate = list(spec.codecs), int(spec.get("seed", 0)), str(spec.bitrate)
    else:
        codecs, seed, bitrate = [None], 0, ""
        audio["lowpass"] = None
    counts = {}
    ctx = multiprocessing.get_context("spawn")
    init = (str(raw), audio, bitrate, via_hz)
    with ctx.Pool(workers or os.cpu_count(), _init_worker, init) as pool:
        for source in spec.sources:
            index = selected_clips(processed, source, split_files)
            if index.empty:
                raise ValueError(f"no clips of '{source}' in {[str(f) for f in split_files]}")
            files = index.groupby("path", sort=False)
            jobs = [(path, part["offset_s"].tolist(),
                     choose_codec(codecs, seed, part["track_id"].iloc[0]))
                    for path, part in files]  # fmt: skip
            rows = []
            with open(partial / f"{source}.i16", "wb") as out:
                for i, ((_, part), clips, job) in enumerate(
                    zip(files, pool.imap(_job, jobs, chunksize=4), jobs, strict=True), 1
                ):
                    out.write(clips.tobytes())
                    for _, row in part.iterrows():
                        rows.append({**row.to_dict(), "row": len(rows), "codec": job[2]})
                    if i % 2000 == 0 or i == len(jobs):
                        print(f"{name}/{source}: {i}/{len(jobs)} files", flush=True)
            pd.DataFrame(rows).to_csv(partial / f"{source}.index.csv", index=False)
            meta = {
                "source": source, "clips": len(rows), "clip_samples": clip_samples(cfg.audio),
                "dtype": "int16", "perturbation": name,
                "spec": OmegaConf.to_container(spec, resolve=True), "audio": audio,
                "codec_counts": pd.Series([r["codec"] for r in rows]).value_counts().to_dict(),
                "lowpass": audio["lowpass"],
                "versions": {"soxr": version("soxr"), "numpy": version("numpy"),
                             "ffmpeg": ffmpeg_version()},
                "git_commit": _git_commit(),
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
            }  # fmt: skip
            (partial / f"{source}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            counts[source] = len(rows)
    write_manifest(partial, partial / MANIFEST_NAME)  # lists the files before it writes itself
    partial.rename(target)
    return counts
