"""Perturbed copies of cached clips (E7 codec control, E3 band diagnostic, E4 format check,
E5 robustness).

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
The `lowpass` transform starts from the cached clip instead, and only narrows the band: a second
FIR with lower edges, then the RMS level and 16 bit again. The cache's filter is flat to 7 kHz,
so the result equals filtering the raw audio at the lower edges, up to one more 16-bit rounding.
It needs no raw files and runs on either machine (E1 band check).
The `effect` transform also starts from the cached clip: one manipulation of E5
(`aigm.audio.effects`: pitch shift, time stretch, EQ, reverb, noise, codec at the working rate),
then the conversion of `prepare` again (crop or pad, the common low-pass, RMS level, 16 bit), as
if the manipulated audio had been given to `prepare`. It runs on either machine.
A spec may list `generators` to perturb only those clips (E4: Echoes `musicgen` WAV to MP3).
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
from aigm.audio.effects import KINDS, apply_effect
from aigm.audio.io import decode, ffmpeg_version
from aigm.audio.resample import resample, to_mono
from aigm.data.cache import open_array, read_index, write_manifest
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


def _init_worker(raw: str, audio: dict, bitrate: str, via_hz: int | None = None,
                 from_cache: bool = False, effect: dict | None = None) -> None:  # fmt: skip
    """`raw` is the processed cache when `from_cache` (lowpass and effect transforms)."""
    _worker.update(raw=Path(raw), audio=OmegaConf.create(audio), bitrate=bitrate, via_hz=via_hz,
                   from_cache=from_cache, effect=effect)  # fmt: skip


def _from_cache(x: np.ndarray, clip_id: str) -> np.ndarray:
    audio, effect = _worker["audio"], _worker["effect"]
    if effect is not None:
        x = apply_effect(x, audio.sample_rate, effect, clip_id, audio.resample_quality)
    return finish_clip(x, audio)


def _job(item: tuple[str, list[float], str | None, list[str]]) -> np.ndarray:
    path, offsets, codec, _ = item
    if _worker["from_cache"]:  # `path` is the source, `offsets` are rows, then the clip ids
        cached = open_array(_worker["raw"], path)
        return np.stack([_from_cache(cached[int(r)].astype(np.float64) / 32768.0, clip_id)
                         for r, clip_id in zip(offsets, item[3], strict=True)])  # fmt: skip
    return codec_clips(_worker["raw"] / path, offsets, codec, _worker["bitrate"], _worker["audio"],
                       _worker["via_hz"])  # fmt: skip


def narrower_lowpass(spec: DictConfig, audio: DictConfig) -> dict:
    """The low-pass of a `lowpass` transform; refuses edges that the cache has already removed."""
    cached = audio.lowpass
    if cached is None or spec.passband_hz >= spec.stopband_hz:
        raise ValueError("the lowpass transform needs a cache with a low-pass "
                         "and passband < stopband")  # fmt: skip
    if spec.stopband_hz > cached.passband_hz:
        raise ValueError(f"stopband {spec.stopband_hz} Hz is above the cache's flat band "
                         f"({cached.passband_hz} Hz); the cache can only be narrowed")  # fmt: skip
    return {"passband_hz": float(spec.passband_hz), "stopband_hz": float(spec.stopband_hz),
            "attenuation_db": float(cached.attenuation_db)}  # fmt: skip


def selected_clips(processed: Path, source: str, split_files: list[Path],
                   generators: list[str] | None = None) -> pd.DataFrame:  # fmt: skip
    """Index rows of `source` that appear in the split files, in index order; with `generators`,
    only the clips of those generators."""
    ids = pd.concat([pd.read_csv(f, dtype={"clip_id": str}, keep_default_na=False)
                     for f in split_files])  # fmt: skip
    ids = set(ids.loc[ids["source"] == source, "clip_id"])
    index = read_index(processed, source)
    keep = index["clip_id"].isin(ids)
    if generators is not None:
        keep &= index["generator"].isin(generators)
    return index[keep].reset_index(drop=True)


def perturb(name: str, spec: DictConfig, cfg: DictConfig, force: bool = False,
            workers: int | None = None) -> dict:  # fmt: skip
    """Build the perturbed set `name` described by `spec` (an entry of perturbations.yaml)."""
    if spec.transform not in ("codec", "nolowpass", "lowpass", "effect"):
        raise ValueError(f"unknown transform '{spec.transform}'")
    effect = None
    if spec.transform == "effect":
        effect = OmegaConf.to_container(spec.effect, resolve=True)
        if effect.get("kind") not in KINDS:
            raise ValueError(f"unknown effect '{effect.get('kind')}', expected one of {KINDS}")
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
    generators = list(spec.generators) if spec.get("generators") is not None else None
    audio = OmegaConf.to_container(cfg.audio, resolve=True)
    if spec.transform == "codec":
        codecs, seed, bitrate = list(spec.codecs), int(spec.get("seed", 0)), str(spec.bitrate)
    elif spec.transform == "effect":  # keeps the cache's low-pass; records a codec effect
        codecs, seed, bitrate = [effect.get("codec")], 0, ""
    else:
        codecs, seed, bitrate = [None], 0, ""
        audio["lowpass"] = None
    if spec.transform == "lowpass":
        audio["lowpass"] = narrower_lowpass(spec, cfg.audio)
    counts = {}
    ctx = multiprocessing.get_context("spawn")
    # lowpass and effect: workers read the processed cache, not raw files
    from_cache = spec.transform in ("lowpass", "effect")
    init = (str(processed if from_cache else raw), audio, bitrate, via_hz, from_cache, effect)
    with ctx.Pool(workers or os.cpu_count(), _init_worker, init) as pool:
        for source in spec.sources:
            index = selected_clips(processed, source, split_files, generators)
            if index.empty:
                raise ValueError(f"no clips of '{source}' (generators {generators}) in "
                                 f"{[str(f) for f in split_files]}")  # fmt: skip
            if from_cache:  # chunks of 256 cached rows, in index order
                files = index.groupby(index.index // 256, sort=True)
                jobs = [(source, part["row"].tolist(), codecs[0], part["clip_id"].tolist())
                        for _, part in files]  # fmt: skip
            else:
                files = index.groupby("path", sort=False)
                jobs = [(path, part["offset_s"].tolist(),
                         choose_codec(codecs, seed, part["track_id"].iloc[0]), [])
                        for path, part in files]  # fmt: skip
            rows, unit = [], "chunks of 256 clips" if from_cache else "files"
            with open(partial / f"{source}.i16", "wb") as out:
                for i, ((_, part), clips, job) in enumerate(
                    zip(files, pool.imap(_job, jobs, chunksize=4), jobs, strict=True), 1
                ):
                    out.write(clips.tobytes())
                    for _, row in part.iterrows():
                        rows.append({**row.to_dict(), "row": len(rows), "codec": job[2]})
                    if i % 2000 == 0 or i == len(jobs):
                        print(f"{name}/{source}: {i}/{len(jobs)} {unit}", flush=True)
            pd.DataFrame(rows).to_csv(partial / f"{source}.index.csv", index=False)
            meta = {
                "source": source, "clips": len(rows), "clip_samples": clip_samples(cfg.audio),
                "dtype": "int16", "perturbation": name,
                "spec": OmegaConf.to_container(spec, resolve=True), "audio": audio,
                "codec_counts": pd.Series([r["codec"] for r in rows]).value_counts().to_dict(),
                "lowpass": audio["lowpass"], "effect": effect,
                "versions": {"soxr": version("soxr"), "numpy": version("numpy"),
                             "pedalboard": version("pedalboard"),
                             "ffmpeg": ffmpeg_version()},
                "git_commit": _git_commit(),
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
            }  # fmt: skip
            (partial / f"{source}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            counts[source] = len(rows)
    write_manifest(partial, partial / MANIFEST_NAME)  # lists the files before it writes itself
    partial.rename(target)
    return counts
