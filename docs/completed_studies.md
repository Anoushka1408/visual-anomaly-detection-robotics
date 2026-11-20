# Completed studies and reproduction

These measurements extend the proposal work. They do not establish independent
deployment validation. The data-exposure audit in [calibration_protocol.md](calibration_protocol.md)
still applies.

## Robot temporal robustness

The full run completed eight corruptions, each on 2,700 frames in 18 windows,
with both persistent and burst schedules. All ten predefined aggregators were
evaluated. See [protocol](temporal_robustness.md),
[measurements](../results/temporal_robustness/comparison.csv) and
[persistent](../results/temporal_robustness/persistent_curves.png) /
[burst](../results/temporal_robustness/burst_curves.png) figures.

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

## MVTec reference and localization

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
tables are under [results/mvtec_reference](../results/mvtec_reference).
Pixel masks are resized with nearest-neighbour interpolation to 256 square,
then center-cropped to 224, aligned with the model's preprocessing. Metrics refer
to that crop, not native-resolution images. AUPRO averages connected regions
equally and integrates normalized overlap up to background FPR 0.3.
Image labels remain the original labels even when a defect lies outside the crop.
Static images are not presented as genuine temporal video.

    python -m experiments.run_mvtec --categories bottle cable carpet --conditions motion_9 motion_25 gaussian_1 gaussian_3 dark_0.5 bright_1.6 occlusion_10 occlusion_25

## Original scenario transfer protocol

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

## Runtime and memory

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
[summary.json](../results/runtime/summary.json) and
[timings.csv](../results/runtime/timings.csv).

    python -m experiments.benchmark_runtime --dest C:\hazards_raw_subset

## Dashboard and checks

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

The full Python suite passed 107 tests. The HALT-F1 calibration helper implements
the proposal objective, including whole tied-score groups and a deterministic
tie break. It has not been fitted or deployed on exposed project data.
Docker build/run remains unverified because Docker is unavailable locally.

## Offline tracking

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
[baseline protocol audit](baseline_protocol.md), including the pinned author source
revision and its scale/scenario mapping.

The serving model now explicitly resizes the entire frame to 256 square; its
heatmap and image are displayed at 224 square with matching geometry. This fixes
an earlier display-only center crop that could misalign edge features. The API
retains the crop_png field name for compatibility. A border-preservation regression
test covers the fix. MVTec's separately declared 224-center-crop localization
protocol is unchanged.

## Final matched transfer measurements

Both runs completed on the identical manifest, verified again before combining
their tables. See [comparison CSV](../results/scenario_comparison/comparison.csv)
and [figure](../results/scenario_comparison/comparison.png).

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
