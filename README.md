# aigm-detection

Code for the course work "Detecting AI-Generated Music Using Neural Networks"
(Vilnius University, Faculty of Mathematics and Informatics, Software Engineering, 4th year).

This guide covers three things: setting up a machine, downloading the datasets, and running the
experiments. The thesis text itself lives outside this repository (Overleaf / `thesis/` folder).

**Status (2026-11-23):** setup, dataset download, the data layer, training and evaluation, the
Docker image, run queue, model cache, outbox, registry and CI are implemented; see section 4.
The experiments have not been run yet; section 5 lists them. Published numbers and upstream
settings are in [docs/upstream.md](docs/upstream.md).

## 1. Machine setup

Everything runs inside WSL 2 (Ubuntu 24.04) on Windows 11 with an NVIDIA GPU.
Two machines are used: an RTX 4070 SUPER (12 GB) and an RTX 3070 Laptop (8 GB).

1. **Windows side**
   - Current NVIDIA driver (the Windows driver also serves WSL; do not install a Linux driver).
   - WSL 2 with Ubuntu 24.04: `wsl --install -d Ubuntu-24.04`
   - Docker, one of:
     - Docker Desktop with *Settings → Resources → WSL integration* enabled for the Ubuntu
       distro (used on the 8 GB machine), or
     - the native Docker engine installed inside Ubuntu together with the NVIDIA Container
       Toolkit (used on the 12 GB machine).

2. **Inside Ubuntu**

   ```bash
   sudo apt update && sudo apt install -y git curl
   curl -LsSf https://astral.sh/uv/install.sh | sh      # Python and dependency manager
   ```

3. **Check the GPU** — both commands must print the name of your card:

   ```bash
   nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
   docker run --rm --gpus all ubuntu:24.04 nvidia-smi --query-gpu=name --format=csv,noheader
   ```

4. **Get the code.** Keep the repository in the Linux home directory, not under `/mnt/c`
   (file access across the Windows boundary is several times slower).

   ```bash
   cd ~ && git clone git@github.com:NikitaMotiejatis/aigm-detection.git && cd aigm-detection
   ```

5. **Network (Tailscale).** Both machines join one tailnet so that they reach the MLflow server
   (section 4, *Tracking server*) under the fixed name `aigm-mlflow`. Install inside Ubuntu
   (WSL 2 on Ubuntu 24.04 runs systemd, which `tailscaled` needs):

   ```bash
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo tailscale up --hostname=aigm-a     # on A; use --hostname=aigm-b on B
   tailscale status                        # aigm-a, aigm-b and aigm-mlflow must be listed
   ```

   MagicDNS must be on (the default) so that the names resolve. If Tailscale inside WSL gives
   trouble, install it on Windows instead and set `networkingMode=mirrored` under `[wsl2]` in
   `%UserProfile%\.wslconfig`. To open the MLflow UI in a Windows browser, Tailscale must be
   installed on Windows as well; with it only inside WSL, `curl` works but the browser does not.

   **Check the WSL network MTU.** If `eth0` in WSL has MTU 1280, Tailscale's encrypted packets do
   not fit through it. Small requests such as `/health` and the UI still work, but uploads to
   MLflow hang (a training run sits idle with almost no CPU use). Check and fix it:

   ```bash
   ip link show eth0                               # look for "mtu 1500"
   sudo ip link set dev eth0 mtu 1500              # if it is lower
   ping -c 3 -M do -s 1252 aigm-mlflow             # must get replies
   ```

   To keep the setting after a WSL restart, add this line to the existing `[boot]` section of
   `/etc/wsl.conf` (do not add a second `[boot]`), then run `wsl --shutdown` from PowerShell:

   ```ini
   command = ip link set dev eth0 mtu 1500
   ```

## 2. Datasets

All data goes to `data/raw/` (ignored by git). Set `DATA_DIR=/some/path` to store it elsewhere.
Downloads resume when interrupted and skip datasets that are already present.

| Dataset | Command | Download | Role |
|---|---|---|---|
| FakeMusicCaps | `scripts/download_data.sh fakemusiccaps` | 12.9 GB | Generated class: 5 text-to-music models × 5,521 ten-second clips |
| MusicCaps | `scripts/download_data.sh musiccaps` | ~9 GB | Real class for FakeMusicCaps (the same 5,521 clips, human-made) |
| FMA small | `scripts/download_data.sh fma-small` | 7.7 GB | Real music (8,000 clips of 30 s) for zero-shot training |
| Echoes | `scripts/download_data.sh echoes` | 8.6 GB | Unseen-generator test set: 12 generators, 4,468 tracks |
| FMA medium | `scripts/download_data.sh fma-medium` | 23.8 GB | Optional, 25,000 real clips |

`scripts/download_data.sh core` downloads the first four (about 40 GB; allow roughly twice that
while archives are being extracted).

Things to know:

- **FakeMusicCaps contains no real audio.** The archive has five folders, one per generator
  (`MusicGen_medium`, `musicldm`, `audioldm2`, `stable_audio_open`, `mustango`); files are named
  `<YouTube id>.wav` after the MusicCaps clip whose caption was used as the prompt.
- **MusicCaps is cut from YouTube**, because the dataset is published only as a list of video IDs
  and timestamps. Some videos no longer exist, so fewer than 5,521 clips will arrive; the missing
  ones are listed in `data/raw/musiccaps/failed.csv`. Expect the download to take a few hours.
  Re-running the command only fetches what is missing. We must both use the same set of real
  clips, so the download is done on one machine only (the 12 GB one); the other machine receives
  the converted data on an external disk and does not run the download scripts.
- **Licences:** FakeMusicCaps is CC BY-NC 4.0, Echoes is CC BY-SA 4.0, FMA tracks carry
  per-track Creative Commons licences. Research use only; do not redistribute the audio.
- SONICS and M6, which appear in the literature, are not used: SONICS requires downloading
  48,000 full songs from YouTube, and M6 is available only on request.

Resulting layout:

```
data/raw/
├── fakemusiccaps/{MusicGen_medium,musicldm,audioldm2,stable_audio_open,mustango}/<ytid>.wav
├── musiccaps/<ytid>.wav, musiccaps-public.csv, failed.csv
├── fma_small/<000-155>/<track id>.mp3
├── fma_metadata/
└── echoes/
```

## 3. Thesis

The thesis is a LaTeX project (class `VUMIFPSkursinis.cls`, entry point `main.tex`).

- **Overleaf:** upload the folder and set *Menu → Compiler → XeLaTeX*.
- **Locally:** install TeX Live and the VS Code extension *LaTeX Workshop*; the project's
  `latexmkrc` selects XeLaTeX and Biber. Build from the command line with `latexmk main.tex`.

## 4. Development

```bash
uv sync                # creates .venv with all dependencies (PyTorch included, several GB)
uv run aigm --help     # the command-line entry point
make lint test         # ruff and pytest (synthetic audio, no datasets needed)
```

### Data layer

Settings are in `configs/data.yaml`; any of them can be overridden as `key=value` after a
command. Models never read the raw files: every source is converted once into a cache of
16 kHz mono 10-second clips (`data/processed/`, about 27 GB) that all later steps read.

```bash
uv run aigm audit            # statistics and mean spectra of the raw audio -> results/
uv run aigm prepare all      # machine A only: build the cache (refuses to replace an existing one)
uv run aigm make-splits      # machine A only: write splits/*.csv and splits/SPLITS.md
uv run aigm data manifest    # machine A only: write splits/CACHE.sha256
uv run aigm data verify      # either machine: compare data/processed/ with splits/CACHE.sha256
scripts/export_cache.sh /mnt/e/aigm-detection   # machine A: copy the cache to the external disk
```

Conversion: decode, mix to mono, resample to 16 kHz, cut into 10 s clips, apply one low-pass
(flat to 7.0 kHz, fully attenuated from 7.4 kHz) to every clip of every source, scale to
-20 dBFS RMS, store as 16-bit. FakeMusicCaps and MusicCaps give one clip per file, FMA small
three per track, Echoes up to six per track.

**Machine B** does not download or convert anything. Copy `processed/` from the external disk
to `data/processed/` and run `uv run aigm data verify`; it must print `OK`.

The split files in `splits/` are part of the repository and are never regenerated;
`splits/SPLITS.md` lists what is in them.

### Training and evaluation

```bash
uv run aigm train --config configs/smoke.yaml     # small CNN, 64 synthetic clips, CPU, no dataset
uv run aigm train --config configs/e1_indomain.yaml seed=1
uv run aigm train --config configs/e1_indomain.yaml model.name=mobilenet_v2
uv run aigm train --config configs/e1_indomain.yaml model.name=smallcnn model.pretrained=false
uv run aigm eval --run <mlflow run id> --testset fmc_test
```

Set `MLFLOW_TRACKING_URI` first, otherwise runs go to a local MLflow store. Test sets are named in
`configs/testsets.yaml`. Scores are log-odds of "generated"; clip scores are averaged per track
before metrics are computed, and accuracy and F1 use the threshold of the validation EER. A run
started from a working tree with uncommitted changes is tagged `dirty=true`.

### Image and run queue (machine A)

```bash
make image                       # builds aigm:<commit> (~10 GB), then removes older aigm images
make submit EXP=smoke            # one CPU run in the image, logged to MLFLOW_TRACKING_URI
make submit EXP=e1_indomain      # 3 models x 3 seeds
make submit EXP=e1_indomain ARGS="--slots 2 --dry-run"
```

Sweeps are defined in `configs/sweeps.yaml`. Before each run the queue asks MLflow whether a
finished run with the same config and seed exists on a clean commit, and skips it, so repeating
the command resumes a sweep. Commit first: runs from an image with uncommitted changes are tagged
`dirty=true` and do not count as finished. A failed run does not stop the sweep.

### Registry, model cache and outbox

```bash
uv run aigm register e1_indomain --suffix fmc    # best run per model -> resnet18-fmc, ...
uv run aigm pull                                 # cache current registry models in models/
uv run aigm eval --model resnet18-fmc --testset fmc_test
uv run aigm sync                                 # upload results waiting in outbox/
```

`aigm eval` writes its complete result to `outbox/` and then uploads it. If the server is
unreachable, the result stays there until `aigm sync`, and models already in `models/` remain
usable. Uploading the same entry twice creates one run.

### Band check for E1 (6.5 kHz low-pass)

```bash
uv run aigm perturb lowpass6500        # E1 train, val and test clips cut at 6.5 kHz; either machine
make submit EXP=e1_lowpass6500         # ResNet18, 3 seeds, mel features up to 6.3 kHz
uv run aigm eval --runs-of e1_lowpass6500 --testset fmc_test_lowpass6500
uv run aigm eval --runs-of e1_indomain --testset fmc_test_lowpass6500   # E1 models on the narrower band
```

The common low-pass of the cache has its -6 dB point at 7.2 kHz. This check repeats E1 with the
band cut at 6.5 kHz (flat to 6.3, fully attenuated from 6.7 kHz). If the EER barely changes, the
E1 result does not depend on where the cut sits. The `lowpass` transform starts from the
processed cache, not from `data/raw/`: the cache's filter is flat where the narrower one passes,
so the result equals cutting the raw audio at 6.5 kHz, up to 16-bit rounding.

### Cross-generator generalisation (E2)

```bash
make submit EXP=e2_cross_generator     # real + one generator: 5 generators x 3 models x 3 seeds
make submit EXP=e2_leave_one_out       # real + four generators, one held out: 45 runs
uv run aigm eval --runs-of e2_cross_generator --testset fmc_test
uv run aigm eval --runs-of e2_leave_one_out --testset fmc_test
uv run aigm eval --runs-of e2_cross_generator --testset fmc_val
uv run aigm register e2_cross_generator --suffix fmc-1gen --by unseen_val_eer   # models for E4
```

Training and validation use only the generators in `data.train_generators`, so the threshold for
accuracy and F1 comes from the training generator's validation split. Evaluation on `fmc_test`
logs `<generator>/eer`, `/auc`, `/accuracy`, `/f1` and `/tpr` for all five generators; with the
`train_generators` tag of each evaluation run these give one row of the 5 x 5 EER matrix, or, for
leave-one-generator-out, the result on the held-out generator. In-domain validation EER is 0 for
many E2 runs, so the models for E4 are chosen per family by `--by unseen_val_eer`: the lowest mean
`fmc_val` EER on the four generators a run was not trained on.

### Perturbed test sets and the codec control (E7)

```bash
uv run aigm perturb codec_aac          # machine A: E1 test split through AAC 128 kbps (~1 min)
uv run aigm perturb codec_opus         # the same through Opus 128 kbps
uv run aigm perturb codec_mixed        # generated train + val clips, AAC or Opus per track
uv run aigm eval --runs-of e1_indomain --log-experiment e7_codec \
    --testset fmc_test --testset fmc_test_c1_aac --testset fmc_test_c1_opus \
    --testset fmc_test_c2_aac --testset fmc_test_c2_opus --testset fma_test
make submit EXP=e7_codec_matched       # part 2: ResNet18 trained on codec-matched clips, 3 seeds
make submit EXP=e7_dataset_identity    # part 3: ResNet18, MusicCaps real against FMA real
uv run aigm eval --runs-of e7_codec_matched --testset fmc_test --testset fmc_test_c1_aac \
    --testset fmc_test_c1_opus
uv run aigm eval --runs-of e7_dataset_identity --testset musiccaps_vs_fma
```

Perturbed sets are defined in `configs/perturbations.yaml` and written to `data/perturbed/<name>/`
(`PERTURBED_DIR`) in the cache format, with their own `CACHE.sha256`. They are built on the
machine that uses them and never copied. The codec transform starts from the raw file: resample
to the codec's rate (AAC 44.1 kHz, Opus 48 kHz), encode, decode, store as 16 bit, then convert
exactly as `aigm prepare` does, so a transcoded generated clip takes the same path as a real one.
It therefore needs `data/raw/` and runs on machine A. Rebuilding gives identical audio.

A test set in `configs/testsets.yaml` can read a source from a perturbed set (`perturbation`),
relabel whole sources (`label_by_source`), and name a `baseline` test set; then the evaluation
also scores the baseline and logs `flip_rate_generated`, `flip_rate_real` and per-generator flip
rates (the share of tracks whose decision at the validation threshold changes). Conditions:
`fmc_test` is C0, `fmc_test_c1_*` transcode the generated clips only, `fmc_test_c2_*` both
classes. `--runs-of` evaluates every finished training run of an experiment from a clean commit;
`--log-experiment` puts the results into another MLflow experiment.

### MusicDET (E3)

```bash
make submit EXP=e3_musicdet_zeroshot_musiccaps   # (a) trained on MusicCaps real only, 3 seeds
make submit EXP=e3_musicdet_zeroshot_fma         # (b) trained on FMA small real only, 3 seeds
make submit EXP=e3_musicdet_classcond            # (c) class-conditional, E1 training split
uv run aigm eval --runs-of e3_musicdet_zeroshot_musiccaps --testset fmc_test
uv run aigm eval --runs-of e3_musicdet_zeroshot_fma --testset fmc_test --testset fmc_test_fma_real
uv run aigm eval --runs-of e3_musicdet_classcond --testset fmc_test
# diagnostic: (a) without the common low-pass, as upstream sees the audio (machine A)
uv run aigm perturb nolowpass_real && uv run aigm perturb nolowpass_generated
make submit EXP=e3_musicdet_nolowpass
uv run aigm eval --runs-of e3_musicdet_nolowpass --testset fmc_test_nolowpass
```

`model.name=musicdet` is the `spec-nf` model of MusicDET (`src/aigm/models/musicdet.py`, ported
under its MIT licence): a normalising flow over a log spectrogram whose score is the negative
log-likelihood under the prior of real music, so a higher score means generated. It takes 4 s
crops of the 10 s clips (random in training, the centre one in evaluation, `model.eval_windows`
for more), keeps the spectrogram bins up to `model.f_max_hz` (7000 in the E3 configs, the band
the common low-pass leaves; leave it out for upstream's full 8 kHz) and is trained with
upstream's optimiser settings (`train.optimizer: adam`, `train.schedule: constant`,
`train.grad_clip`). `data.train_real_only: true` trains on the real
clips alone (zero-shot); validation still contains both classes, for the EER and the threshold
used for accuracy and F1, but the epoch is chosen by the mean NLL of the real validation clips,
so a zero-shot model never selects on generated audio. The class-conditional model sees both
classes and only uses the label to choose the prior. Run (a) seed 0 is compared with the
published zero-shot result in `docs/upstream.md`. `fmc_test_fma_real` puts FMA real clips
against the generated ones, for the model that was trained on FMA.

Every evaluation also logs `<generator>/eer_best_direction`, the better of the EERs of the score
and of its negative, and the means over generators `generator_mean_eer` and
`generator_mean_eer_best_direction`. The last one is how MusicDET's `evaluate.py` and Table 1
report results: a generator the model finds *more* like real music than real music counts as
detected there. Report both. The diagnostic `e3_musicdet_nolowpass` trains (a) on clips
converted without the 7.2 kHz low-pass and with all bins up to 8 kHz; its perturbed sets break
decision 2 on purpose and are used for nothing else.

### Cross-dataset evaluation on Echoes (E4)

```bash
# registry names the suite expects (machine A, after the training sweeps)
uv run aigm register e3_musicdet_zeroshot_musiccaps --suffix zeroshot-musiccaps
uv run aigm register e3_musicdet_zeroshot_fma --suffix zeroshot-fma
uv run aigm register e3_musicdet_classcond --suffix classcond
uv run aigm register e7_codec_matched --suffix fmc-codec
# machine B: every model in configs/e4_echoes.yaml on echoes, echoes_vs_musiccaps, echoes_vs_fma
uv run aigm eval --suite configs/e4_echoes.yaml
uv run aigm eval --model resnet18-fmc --model smallcnn-fmc --testset echoes --log-experiment e4_echoes
# format check (machine A, needs data/raw/): Echoes musicgen WAV through MP3 128 kbps
uv run aigm perturb echoes_musicgen_mp3
uv run aigm eval --suite configs/e4_echoes.yaml --testset echoes_musicgen_mp3
```

`--suite` runs a list of registry models on a list of test sets and logs everything to the
suite's experiment. Models not in the registry yet are skipped and named at the end (exit code
1), so the command can be repeated as models arrive; models already done are evaluated again.
Echoes has no real class: on `echoes` the useful number is `<generator>/tpr`, the share of tracks
called generated at the model's validation threshold. `echoes_vs_musiccaps` and `echoes_vs_fma`
add a real pool for EER and AUC; report them separately. A track's score is the mean of its up
to six windows, and the EER interval resamples the source tracks Echoes generated from.

Test sets with `groups` log `<breakdown>/<group>/{eer,auc,tpr}` for groups of generated
tracks against all real ones: `format/{mp3,wav}` (only `musicgen` is WAV), `family/{known,
unseen}` (`known`: musicgen, audioldm and stableaudio, whose relatives are in FakeMusicCaps)
and `type/{TTA,ATA}` (text-to-audio or audio-to-audio, from the manifest). The format check
re-encodes the `musicgen` tracks as the other generators are delivered (MP3 128 kbps, checked
with ffprobe) and scores them against the same tracks as WAV (`echoes_musicgen`), logging the
flip rate. The codec transform starts from `data/raw/`, so this set is built and scored on A.

### Robustness to audio manipulations (E5)

```bash
uv run aigm perturb 'e5_*'                       # 19 sets from the processed cache; either machine
uv run aigm eval --suite configs/e5_robustness.yaml   # machine B: E1, E3 and E7 registry models
```

Each `e5_*` set is the E1-E3 test split (FakeMusicCaps + MusicCaps test) with both classes put
through one manipulation: pitch shift ±1 and ±2 semitones, time stretch to 0.8, 0.9, 1.1 and 1.2
times the speed (then cropped, or padded with silence, to 10 s), a low shelf +6 dB at 200 Hz, a
high shelf -6 dB at 4 kHz, a first-order low-pass at 4 kHz, a small-room and a large-hall reverb
(pedalboard), white noise at 30, 20 and 10 dB SNR, and MP3, AAC and Opus at 64 kbps (ffmpeg).
The `effect` transform starts from the processed cache, so it needs no `data/raw/`: it applies the
manipulation at 16 kHz and then converts as `aigm prepare` does (crop or pad, the common
low-pass, RMS level, 16 bit), as if the manipulated audio had been given to the detector.
Everything is deterministic; the noise is seeded by the clip id, so a rebuild is identical.
The parameters are in `configs/perturbations.yaml`; `aigm perturb` takes a name, a pattern such
as `'e5_*'` or `all`.

The suite scores `fmc_test` and every `e5_*` test set. A test set with a baseline (here
`fmc_test`) logs `baseline_eer`, `eer_change` (EER on the manipulated set minus the clean EER),
`flip_rate_generated` and `flip_rate_real` (share of tracks whose decision at the validation
threshold changes, by class), per-generator flip rates, and stores the artifact
`flips/<testset>_flips.csv` with the clean and manipulated score of every track: the flipped
tracks are the input to E6.

### Attribution analysis of failure cases (E6)

```bash
uv run aigm xai select                                  # cases per model, from stored scores (no GPU)
uv run aigm xai attribute --model resnet18-fmc --limit 20   # timing trial, logs nothing
uv run aigm xai attribute                               # every model in configs/e6_attribution.yaml
uv run aigm perturb 'e6_bandstop_*'                     # step 7: fmc_test with one band removed
uv run aigm eval --suite configs/e6_bandstop.yaml
uv run aigm xai aggregate                               # tables and figures in results/e6/
```

`select` reads the newest clean evaluation of each model on the test sets named in
`configs/e6_attribution.yaml` (artifact `scores/<testset>.csv`) and decides each track at the
model's validation threshold. Groups:
- **F1:** unseen generators called real (E2 models).
- **F2:** Echoes tracks called real.
- **F3:** clips correct when clean and wrong after an E5 manipulation, kept as clean/perturbed
  pairs. The F3 groups need the E5 perturbed sets on the machine.
- **F4:** real tracks called generated.

Each failure group gets as many controls as failures: correctly decided tracks of the same class,
source and generator, so a group is limited by the rarer of the two (at most 200). Windowed
tracks are decided on their mean score, and one window is analysed. Selection is seeded.

`attribute` works on the backbone's 224 x 224 standardised log-mel input (rows: 20 Hz to 7 kHz,
low to high; columns: 10 s), with the detection score as the target. Methods:
- Grad-CAM (last convolutional block);
- Integrated Gradients from silence and from the mean input of 512 training clips, with steps
  doubled from 64 up to 256 while the completeness error is above 5 %;
- occlusion with half-overlapping 16-mel-band x 32-frame patches, whole bands of 4 mel bands,
  and 1 s segments.

The deletion test zeroes the top 5-50 % of 16 x 16 regions (about 9 mel bands x 0.7 s), ranked by
mean attribution, and compares the score drop with deleting random regions of the same size. A
method passes for a model when the 95 % interval of the difference is above 0. Regions, not
pixels: scattered zero pixels are a texture the model never saw, so pixel-wise random deletion
hurts the score more than most maps do and fails every coarse method (measured on 32 clips:
random 20.7 against Grad-CAM 6.3 per pixel; 5.1 against 5.9 per 16 x 16 region).

Each model's run in `e6_attribution` stores the per-clip row and column profiles, deletion
curves, mean maps per group and generator, and full maps of a few examples. Occlusion and
deletion batch every (clip, mask) pair into forward passes of `forward_batch` inputs in mixed
precision (as in evaluation); IG and Grad-CAM run in float32 with `batch_size` clips. A full
ResNet18 run (about 3,000 clips) takes about 13 minutes on the 12 GB GPU (0.25 s per clip, GPU
91-99 % busy); on the 8 GB machine lower `forward_batch` if it runs out of memory.

`aggregate` uses only the methods that pass, per model. It turns the profiles into the share of
attribution per band (0-250 Hz, 250-500 Hz, 0.5-1, 1-2, 2-4, 4-6 and 6-7 kHz), per second, and
the entropy of the map. It then compares failures with controls (Mann-Whitney, bootstrap
interval, Holm correction over the features of a group and method) and, for F3, the perturbed
version of each clip with its clean version (Wilcoxon). It also gives the rank agreement between
methods, the band-removal table (`eer_change` per removed band from the `e6_bandstop` runs) and
its correlation with the attribution share of each band. The CSVs and PDF figures go to
`results/e6/` and are logged as an `aggregate` run. An eval suite may list `run:<id>` for
training runs that are not in the registry.

### Results, tables and figures (machine A)

```bash
make report                           # = aigm report --tables
uv run aigm report                    # results/<experiment>.csv only
uv run aigm report --from-csv         # rebuild tables and figures from the committed CSVs, no MLflow
```

`aigm report` reads the experiments listed in `configs/report.yaml` from MLflow and writes one
CSV per experiment to `results/`. A row is one finished run that is not `dirty`, with its run
id, git commit, machine, cache and split hashes. Evaluation rows also carry the model, seed and
parameters of the training run they evaluate. If a run was evaluated on a test set more than
once, only the newest evaluation is kept. The command refuses to run while `outbox/` holds
results (run `aigm sync` first).

`--tables` also builds the tables defined in `configs/report.yaml`. For each table it writes
`results/tables/<name>.tex` (a booktabs `tabular` in a `table` float with its caption and
`\label{tab:<name>}`, mean ± sd over seeds, best value in bold),
`<name>.csv` (the same values) and `<name>.trace.csv` (the run ids behind every cell). Heatmaps
go to `results/figures/<name>.pdf`. `tests/test_report.py` recomputes every table cell from the 
run ids in its trace, and checks that every number in each `.tex` file is one of them.

### Publication on the Hugging Face Hub

```bash
uv run --group publish python scripts/publish_hf.py           # builds outputs/hf/<model>/, uploads nothing
uv run --group publish python scripts/publish_hf.py --upload --namespace <hf-user-or-org>
```

For every registry model in the local cache, the script builds a folder with:

- `model.safetensors` and the resolved `config.yaml`
- `meta.json`, with the validation threshold and the training run
- the split files with `SHA256SUMS`
- the results tables as CSV
- a model card (`README.md`) generated from `results/*.csv`: training data, metrics, the codec
  confound, intended use

The licence is CC BY-NC 4.0. No audio and no MLflow history are included. With `--upload`, each
folder goes to a private repository `<namespace>/aigm-<model>`; it needs `hf auth login`. Run
it once, after the tables are final.

### Backup and read-only mirror

```bash
BACKUP_DISK=/mnt/e/aigm-detection scripts/mlflow_backup.sh   # machine A
make mlflow-mirror                                           # machine B, http://localhost:5001
make mlflow-mirror-down
```

The script takes a consistent snapshot of the server's database and artifacts into
`mlflow-mirror/`, then copies it to the external disk and to machine B (`BACKUP_B`, default
`aigm-b`). `make submit` runs it after each real sweep. The mirror is for browsing only.

### Tracking server

One MLflow server holds all runs, artifacts and the model registry. It runs in an unprivileged
LXC container (`aigm-mlflow`, Debian 12) on a Proxmox host that is always on, so it does not
depend on A or B being awake. Its files are in `deploy/mlflow/` (a copy of `/opt/mlflow` in the
container); its data is on the container's mount point `/srv/mlflow` (SQLite database and
artifact folder), which is included in Proxmox backups.

Code finds the server through `MLFLOW_TRACKING_URI`; set it on both machines (e.g. in
`~/.bashrc`), with `<tailnet>` replaced by the tailnet's domain shown by `tailscale status`:

```bash
export MLFLOW_TRACKING_URI=https://aigm-mlflow.<tailnet>.ts.net
curl -s $MLFLOW_TRACKING_URI/health      # prints OK
```

The same URL opens the UI in a browser. No login is configured: MLflow listens on `localhost`
inside the container only, and `tailscale serve` publishes it to the tailnet with HTTPS, so it is
not reachable from the host's LAN.

**Maintenance** (inside the container: `pct enter <id>` on the Proxmox host, or
`ssh root@aigm-mlflow` through Tailscale SSH):

```bash
cd /opt/mlflow
docker compose up -d --build     # start or update; restarts by itself after a crash or reboot
docker compose logs --tail=50    # if the UI or /health stops answering
tailscale serve status           # must show https://aigm-mlflow.<tailnet>.ts.net -> 127.0.0.1:5000
```

**Old CPU.** The Proxmox host has an Intel Core 2 Duo (x86-64-v1, no SSE4.2/AVX). The official
MLflow image crashes on it at start-up with exit code 132 (illegal instruction), because current
numpy and all pyarrow wheels use newer instructions. `deploy/mlflow/Dockerfile` therefore pins
`numpy<2.4` and removes pyarrow, which the tracking server does not need. If the container ever
shows `Restarting (132)` again, a newly loaded library has the same problem. When MLflow is
upgraded, change the version in `uv.lock` and in the `FROM` line together.

**Container setup** (once, on the Proxmox host): unprivileged container with
`features: nesting=1,keyctl=1` (for Docker), `/dev/net/tun` passed in (`pct set <id> --dev0
/dev/net/tun`, for Tailscale), a mount point `mp0: …,mp=/srv/mlflow,backup=1` and
`onboot: 1`. Inside: Docker (`get.docker.com`), Tailscale (`tailscale up --hostname=aigm-mlflow
--ssh`, key expiry disabled in the admin console), `tailscale serve --bg 5000` (needs MagicDNS
and HTTPS certificates enabled for the tailnet), then the files from `deploy/mlflow/` in
`/opt/mlflow`.

**Local server.** The `compose.yaml` in the repository root starts a separate MLflow server on
the machine it runs on (data in `mlflow-data/`), for testing without the shared server:

```bash
make mlflow-up      # http://localhost:5000; set MLFLOW_TRACKING_URI=http://localhost:5000
make mlflow-down    # stop it (runs are kept)
```

Runs logged there stay on that machine and are not part of the shared results.

## 5. Experiments (not run yet)

| # | Experiment | Data |
|---|---|---|
| 1 | Supervised baselines in-domain: ResNet18, MobileNet, small CNN on spectrograms | FakeMusicCaps + MusicCaps |
| 2 | Cross-generator: train on one generator, test on the other four | FakeMusicCaps + MusicCaps |
| 3 | MusicDET, zero-shot (real music only) and class-conditional | FMA / MusicCaps for training, FakeMusicCaps for testing |
| 4 | Cross-dataset: all trained models evaluated without retraining | Echoes |
| 5 | Robustness: pitch shift, time stretch, EQ, reverb, noise, 64 kbps MP3/AAC/Opus | test sets of 1–3 |
| 6 | Attribution analysis (Grad-CAM, Integrated Gradients, Occlusion) of failure cases | failures from 2, 4, 5 |
| 7 | Codec control: E1 models on test clips with matched codecs, a codec-matched ResNet18, MusicCaps real vs FMA real | FakeMusicCaps + MusicCaps, FMA small |

Every training run is a container started with `docker run --gpus all` that logs parameters,
metrics and the model to one MLflow server. The 12 GB machine trains; the 8 GB machine runs
evaluation and attribution; both reach MLflow on the Proxmox host over Tailscale.
