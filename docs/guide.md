# Project guide

This is the single guide for setup, the dashboard, code structure and experiment commands.
The companion [research report](research.md) covers findings, limitations and remaining work.

## Compact repository and results

The 109 original measured artifacts are preserved byte-for-byte in
[results/evidence.zip](../results/evidence.zip). The [summary table](../results/summary.csv)
combines compact result tables; source_file identifies each table, and blank cells
mean that a metric does not apply to that study. Scores, manifests, original tables,
figures and provenance are all in the archive, not discarded.

Before running commands that read existing results, restore them from the repository root:

```text
python scripts/restore_results.py
```

Restoration recreates the original paths under results/ without overwriting modified files.
These expanded outputs are ignored by Git. To inspect elsewhere use
`python scripts/restore_results.py --output <directory>`. The archive is a historical
snapshot, not automatically updated by new experiments. Keep new results separate
until intentionally publishing a new snapshot. Code/input hashes still govern reuse.

Existing local caches and model work directories were moved under results/_work/previous/.
They are retained locally and excluded from Git; they are not needed to read archived results.
If reusing a cache, return it to its original path only after verifying the run identity.
Raw datasets, model checkpoints, venv and node_modules remain local dependencies.

There are no empty tracked files. Small __init__.py files intentionally identify Python
packages. Old phase scripts remain because they reproduce distinct measured studies.
The original proposal PDF remains unchanged.

## Navigation

- [Setup](#setup)
- [Architecture](#architecture)
- [Reproduction](#reproduction)


<a id="setup"></a>

## Environment and data setup

Run commands from the repository root. Local completed model experiments used
Windows and Python 3.13. CI and the unverified Dockerfile target Python 3.11;
the proposal's Python 3.12 environment still needs a verified installation/run.

### Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/verify_env.py
```

On POSIX shells, activate with `source venv/bin/activate`. For tests without ML
weights or datasets, install `requirements-ci.txt` instead and run `python -m pytest -q`.
For dashboard development also run `npm ci`, `npm run check:ui`, and `npm run build:ui`.

`requirements.txt` lists direct project dependencies. Faiss, Albumentations,
PyYAML and tqdm are no longer explicit requirements because project code does
not use them directly. Libraries may still install some as transitive dependencies.
The measured anomalib implementation uses PyTorch distance search.
`requirements-tested.txt` and `results/environment/packages.json` preserve the
older measured environment; neither is a complete portable dependency lock.

### Optional model installation check

```text
python scripts/sanity_check_patchcore_mvtec.py
```

This separate onboarding check can download MVTec bottle through anomalib and
build a small memory bank. It does not reproduce the declared reference study's
calibration split and must not replace its recorded results. Outputs are ignored
under `results/sanity_check/`. CPU execution is supported but can be slow.

### v3 robot embeddings and metadata

```text
python scripts/download_hazards_robots.py --dest ./data/hazards_robots
```

The downloader verifies archive checksums. Extract metadata and embeddings so
these paths exist:

```text
data/hazards_robots/metadata/metadata/
data/hazards_robots/embeddings/embeddings/
```

Use an archive tool, or on a shell with unzip:

```text
cd data/hazards_robots
unzip metadata.zip -d metadata
unzip embeddings.zip -d embeddings
unzip validation_set.zip -d validation_set
```

Return to the repository root before running experiments. The v3 environments
are within Corridors; they are not Factory and Tunnel.

### Raw robot sample and original scenarios

The historical raw-image baseline starts with:

```text
python scripts/fetch_raw_subset.py --dest C:\hazards_raw_subset
python scripts/phase4_patchcore_raw.py --dest C:\hazards_raw_subset
python scripts/phase4_bootstrap.py
```

These commands download data/build a memory bank and can take substantial time.
Existing trained checkpoints can instead be supplied through `PATCHCORE_CKPT`.
Do not regenerate thresholds merely to launch the dashboard: historical threshold
scripts use exposed test data and do not establish independent calibration.

For the distinct original Corridors/Factory/Tunnel sample:

```text
python -m experiments.scenario_data
```

Follow [completed studies](guide.md#reproduction) for study commands and
[architecture](guide.md#architecture) for resumable sequence processing. Completed
outputs are evidence, not scratch space: after source changes, choose a new
`--output` directory when a runner reports a provenance mismatch.


<a id="architecture"></a>

## Project structure

- `app/`: runtime API, detector adapters, rendering, dashboard, camera checks, temporal scorer and FSM.
- `experiments/`: reusable sequence planning, validation, model loading, metrics,
  content-addressed score caching, and the temporal experiment runner.
- `scripts/`: reproducible command-line entry points and historical experiments.
- `tests/`: runtime, experiment logic and interruption/recovery checks; no model download.
- `results/`: small measured artifacts, with temporal runs under `results/temporal/`.
- `docs/`: proposal, experiment instructions and architecture.

The five root `setup_*.py` generators were removed. They embedded obsolete copies
of source files and could overwrite fixes; Git history preserves them.
Historical phase 2-6 experiments remain because they reproduce reported results.

### Temporal experiment

Run from the repository root:

    python -m experiments.run_temporal --dest C:\hazards_raw_subset --plan-only
    python -m experiments.run_temporal --dest C:\hazards_raw_subset --prepare-only
    python -m experiments.run_temporal --dest C:\hazards_raw_subset --smoke
    python -m experiments.run_temporal --dest C:\hazards_raw_subset

Use `--local-only` to prohibit downloads, `--ckpt` to override the configured model,
and `--output` for a separate experiment directory. Rerun the same command after
interruption: successful scoring chunks are saved atomically and reused.
Checkpoint/image hashes and anomalib version must match before cached scores
are accepted. Do not run concurrent writers against the same output directory.

Artifacts: `manifest.csv`, `sequence_cache.json`, `scores.csv`,
`comparison.csv`, and `run.json`. Smoke mode prepares only 12 sampled images, has a separate cache, and does not
produce a scientific evaluation. Model loading remains lazy so unit tests need
no PyTorch or dataset.

Windows remain in one environment and do not overlap. Metadata is aligned by
frame ID. Every sampled position must exist; missing images and scores cause
failure instead of silently shifting hazard onset timing.

### Interpretation

The comparison uses a fixed grid of raw/mean/median/EMA scores and existing
thresholds. It is exploratory: the deployed Halt threshold already used test
labels. Do not claim independent final test performance or deploy a selected
setting based on this table. Median delay excludes undetected events; read it
alongside event-detection rate. Delay defaults to sampled frames; supply
`--fps` only after verifying the original recording rate.

FSM evaluation now reuses the same scores without reloading the model:

    python scripts/phase7_stream_fsm.py

It saves `fsm_grid.csv`, `fsm_crossfit.csv`, and `fsm_run.json`. The delay cap
is expressed in sampled frames (`--delay-cap-frames`); there is no implicit FPS.
The old `--dest/--ckpt/--reuse/--write` scoring/deployment options are replaced
by `--scores` and the separate resumable runner. Its window-level split is
exploratory and does not establish independent recording-level validation. The application now serves individual frames and bounded video clips through
`/predict/clip`. `app/video.py` handles sequential decoding; `app/decisions.py`
creates a fresh causal scorer and FSM for each clip. The camera-health guard
applies after the FSM. Dashboard assets live separately in `app/static/`.
Live camera streaming and independent deployment calibration remain pending.

### Plot saved results

    python scripts/plot_temporal_results.py

This exports a static figure comparing frame recall/false positives and event
false Halts/delay. Consult event-detection rate in the CSV alongside the delay
plot; missed events are not assigned an artificial delay.

### Module ownership after the November 2026 review

| Module | Responsibility |
| --- | --- |
| app/main.py | FastAPI routes, lifespan, upload bounds and response orchestration |
| app/detectors.py | Lazy real-model adapter and explicitly configured mock detector |
| app/rendering.py | Full-frame heatmap/image encoding and heuristic bounding region |
| app/decisions.py | Compose temporal scoring, FSM and camera-health guard |
| app/temporal.py, app/fsm.py | Per-stream causal state; no experimental data access |
| app/video.py | Bounded sequential video decode, sampling and timestamps |
| app/quality.py | Camera-health measurements and flags |
| experiments/transfer.py | Shared manifest checks, transfer metrics and CLIP distance scoring |
| experiments/calibration_policy.py | HALT-F1 and precision-target threshold algorithms |
| experiments/run_*.py | Study orchestration, configuration and provenance |
| experiments/inference.py, scoring.py | Batched research inference and resumable score cache |
| scripts/ | User-facing utilities and historical reproducible studies |

Dependencies flow from runners/routes to shared logic. Tests import packages
explicitly; pytest no longer adds the scripts directory to the import path.
Direct historical script commands still add the repository root where required.
No runtime module imports a research runner. Serving and batch inference adapters
remain distinct because their inputs, return values and timing scopes differ.

### Source changes and existing evidence

Measured artifacts under results/ were generated before the cleanup, at repository
revision 6361765 or its preceding development state. Existing hashes retain their
original meaning. Do not regenerate identities to make old measurements appear
current. The transfer runners now fingerprint their extracted shared logic;
changed identities correctly require a fresh output directory for a new run.
The runtime benchmark now fingerprints all runtime Python modules for future runs.

### Why some similar-looking files remain

- app/fsm.py implements state transitions; experiments/fsm.py evaluates a policy grid.
- app/temporal.py scores a stream; experiments/temporal.py measures dataset-level outcomes.
- The phase-5 corruption code reproduces an older JPEG-based study. The newer
  deterministic corruption module has a different protocol; merging them would
  silently change reproducibility.
- fetch_sequences.py exposes configurable planning/download parameters;
  run_temporal.py is the fixed study runner. phase7_temporal_eval.py supports
  score-only re-evaluation without loading images or a model.
- app.js is generated but is required for Python-only serving and Docker.
- The MVTec installation smoke check auto-downloads data; run_mvtec.py uses
  existing local data and an explicitly held-out calibration split.

See [repository review](research.md#status) for findings and remaining work.


<a id="reproduction"></a>

## Completed studies and reproduction

These measurements extend the proposal work. They do not establish independent
deployment validation. The data-exposure audit in [calibration protocol](research.md#calibration)
still applies.

### Robot temporal robustness

The full run completed eight corruptions, each on 2,700 frames in 18 windows,
with both persistent and burst schedules. All ten predefined aggregators were
evaluated. See [protocol](research.md#robustness),
[measurements](../results/evidence.zip) and
[persistent](../results/evidence.zip) /
[burst](../results/evidence.zip) figures.

Median-5 reduces clean false Halt episodes from 3 to 1 but increases median Halt
delay from 4 to 6 sampled frames. Under persistent motion blur of 9 pixels, the
same comparison is 8 to 1 false episodes and 5.5 to 7.5 frames of delay.
Under 25-pixel motion blur and persistent occlusion, almost every normal frame
crosses the Caution threshold. Smoothing cannot repair a sustained score shift:
under 25% persistent occlusion, raw and median-5 AUROC are only 0.731 and 0.738.

The CSV's accuracy, recall and false-positive rate use the **Caution** threshold.
False Halt episodes and Halt delay use the separate **Halt** threshold and state
simulation. Do not confuse these two decision levels. Event detection alone is
misleading when a corrupted normal scene already produces alarms. Six hazard
onsets and unverified recording boundaries do not support a safety guarantee.
The camera-health gate is excluded from this experiment.

Reproduce:

    python -m experiments.run_robustness --dest C:\hazards_raw_subset
    python scripts/plot_robustness_results.py

### MVTec reference and localization

Bottle, cable and carpet are a declared three-category reference, not the full
15-category benchmark. Each uses its own PatchCore memory, seed 0 and 1% coreset.
Every fifth sorted normal training image is reserved for calibration. A fixed
95th-percentile normal calibration threshold is applied to clean and corrupted
tests. No test labels choose that threshold.

| Category | Test images | Image AUROC | Accuracy | Pixel AUROC | AUPRO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bottle | 83 | 1.0000 | 1.0000 | 0.9808 | 0.9213 |
| Cable | 150 | 0.9850 | 0.9400 | 0.9757 | 0.8986 |
| Carpet | 117 | 0.9839 | 0.8889 | 0.9877 | 0.9279 |

All eight corruption conditions are complete for all three categories. Full
tables are under [results/mvtec_reference](../results/evidence.zip).
Pixel masks are resized with nearest-neighbour interpolation to 256 square,
then center-cropped to 224, aligned with the model's preprocessing. Metrics refer
to that crop, not native-resolution images. AUPRO averages connected regions
equally and integrates normalized overlap up to background FPR 0.3.
Image labels remain the original labels even when a defect lies outside the crop.
Static images are not presented as genuine temporal video.

    python -m experiments.run_mvtec --categories bottle cable carpet --conditions motion_9 motion_25 gaussian_1 gaussian_3 dark_0.5 bright_1.6 occlusion_10 occlusion_25

### Original scenario transfer protocol

The original v1 release supplies the actual Corridors, Factory and Tunnel scenes.
The sampled manifest contains 600 normal Corridors training images, 200 normal
Corridors validation images, and 719 Corridors / 241 Factory / 2,284 Tunnel test
images. Source train/validation samples are evenly spaced; test sampling uses
every 25th frame. Archive CRCs and image SHA-256 hashes are verified, and identical
content across train/validation/test splits is rejected.

WRN50 PatchCore and CLIP ViT-B/32 use the same images and source-only normal
memory. Each method's 95th-percentile source validation threshold remains fixed
on both targets. CLIP uses normalized global embeddings and cosine 1-NN distance;
it is not patch-level PatchCore and does not provide localization maps.
Neither target labels nor target training images fit the model or threshold.

    python -m experiments.scenario_data
    python -m experiments.run_transfer
    python -m experiments.run_transfer_clip

This is sampled cross-scenario transfer, not a full-test reproduction of the
published autoencoder baseline. Original release, sample coverage, resolution
and preprocessing differ from that baseline; no measured superiority claim is
justified by subtracting its published AUROC. Recording independence remains
unverified.

### Runtime and memory

A sequential CPU run measured 30 frames after three warmups, with no other
project model experiments running. End-to-end frame analysis has median
454.28 ms, p95 484.07 ms and mean 457.03 ms. The model adapter portion has median
436.90 ms. Peak sampled process RSS was approximately 1.09 GiB. Model parameters
and buffers occupy approximately 131 MiB combined.

Model initialization took 15.23 seconds; the first frame including checkpoint
restore took 0.55 seconds. Initialization can include cache/network checks and
must not be described as pure inference time. These are one-machine observations,
not a real-time guarantee. The pipeline includes temporary-file adaptation,
heatmap encoding and camera-health/decision output, but excludes HTTP transport
and video upload decoding. Other machine activity is not controlled.

Hardware/software identifiers, all timings and input hashes are in
[summary.json](../results/evidence.zip) and
[timings.csv](../results/evidence.zip).

    python -m experiments.benchmark_runtime --dest C:\hazards_raw_subset

### Dashboard and checks

React source now lives in typed `app/static/app.ts`; generated `app.js` is
committed so the Python server needs no Node runtime. Run `npm ci`,
`npm run check:ui` and `npm run build:ui` after source edits. CI checks that
the generated JavaScript matches its TypeScript source.

The optional browser check requires Playwright and an installed Chromium browser:

    pip install playwright
    python scripts/check_dashboard_browser.py

The default executable is Windows Edge; use `--browser` elsewhere. The check
uses a mock model and verifies image upload, six-frame clip analysis, smoothing,
timeline selection, desktop/mobile layout and absence of JavaScript errors.
It verifies interaction, not model accuracy.

The full Python suite passed 107 tests at measurement time; the cleanup suite now passes 118 tests. The HALT-F1 calibration helper implements
the proposal objective, including whole tied-score groups and a deterministic
tie break. It has not been fitted or deployed on exposed project data.
Docker build/run remains unverified because Docker is unavailable locally.

### Offline tracking

    python -m experiments.export_tracking

This exports only completed experiment metadata and comparison tables to a local
W&B offline run under `results/tracking/_work`. It never calls sync or uploads.
No raw images or checkpoints are included. Each source has a SHA-256 fingerprint.
Existing JSON/CSV files remain the primary reproducible measurements.

MVTec figures can be regenerated with `python -m scripts.plot_reference_results`.
Original masks remain unchanged under corruption; occlusion is a nuisance, not
a new annotated defect. The tested anomalib 2.6.2 PatchCore uses PyTorch distance
search rather than Faiss; Faiss is not the backend measured in these runs.

User confirmed on 2026-11-19 that no new untouched recordings are available.
Independent HALT-F1 validation remains blocked. Direct tested package pins are
in requirements-tested.txt; transitive dependencies and cross-platform runtime
compatibility still need validation. pip check found no broken requirements.

The exact published-autoencoder comparison is governed by the
[baseline protocol audit](research.md#baseline), including the pinned author source
revision and its scale/scenario mapping.

The serving model now explicitly resizes the entire frame to 256 square; its
heatmap and image are displayed at 224 square with matching geometry. This fixes
an earlier display-only center crop that could misalign edge features. The API
retains the crop_png field name for compatibility. A border-preservation regression
test covers the fix. MVTec's separately declared 224-center-crop localization
protocol is unchanged.

### Final matched transfer measurements

Both runs completed on the identical manifest, verified again before combining
their tables. See [comparison CSV](../results/evidence.zip)
and [figure](../results/evidence.zip).

| Method | Corridors AUROC | Factory AUROC | Tunnel AUROC |
| --- | ---: | ---: | ---: |
| WRN50 PatchCore | 0.8842 | 0.2712 | 0.7497 |
| CLIP global 1-NN | 0.7905 | 0.4109 | 0.6596 |

Both methods classify every Factory/Tunnel frame as anomalous at the frozen
source threshold. High target recall therefore accompanies 100% target
normal-frame false positives. These results do not support a universally better
transfer method. Patch-level and global-feature scoring differ beyond the backbone.

    python -m experiments.summarize_transfer

The latest runtime numbers supersede the initial pre-fix timing CSV. The initial
median was 233.17 ms; its retained summary is previous_measurement.json. The
reason for the difference was not isolated. The explicit serving transform was
checked against the previous default and produces identical tensors. These
single-machine measurements should not be interpreted as a stable performance
guarantee or a causal slowdown due to the display fix.
