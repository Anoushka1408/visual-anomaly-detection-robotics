# Visual anomaly detection for robotic perception

PatchCore (WideResNet-50, via [anomalib](https://github.com/open-edge-platform/anomalib)) on real robot-camera
footage, with a Normal / Caution / Halt decision layer, a camera-health check and a web dashboard.

Individual project, work in progress. Everything below was measured; the limitations are listed
explicitly in their own section. See the [expose completion tracker](docs/expose_progress.md). See [architecture and temporal experiment instructions](docs/architecture.md).

## What the project does

- **Adopts an existing model** (PatchCore) instead of training new detectors, and evaluates it on
  **Hazards&Robots**, an open dataset of real hazards (cones, tape, boxes, people, debris, ...) recorded by a
  ground robot's front camera in three environments.
- **Compares it with a CLIP nearest-neighbour baseline on the same frames**, with 95% intervals obtained by
  resampling whole label/environment stretches (consecutive frames are near-duplicates, so frame-level resampling
  would overstate certainty).
- **Studies deployment questions:** temporal smoothing of scores, transfer between environments, and
  robustness to blur, lighting changes and occlusion.
- **Serves the result** through a FastAPI endpoint and a React dashboard: upload a frame, get the anomaly
  score, a heatmap, the Normal / Caution / Halt state and a camera-health check.

## Key results

All numbers use the evenly spaced test frames (5,194 frames from 217 label/environment stretches). The detection
threshold is the 95th percentile of scores on clean validation frames.

| Method | AUROC (95% CI) | Accuracy | Recall | False alarms |
|---|---|---|---|---|
| PatchCore, WideResNet-50, 600 training frames | **0.961** (0.943 to 0.974) | **89.4%** | **86.9%** | 5.8% |
| CLIP 1-NN, same 600 training frames | 0.915 (0.877 to 0.943) | 82.4% | 76.0% | 5.5% |
| CLIP 1-NN, all 47,157 training frames | 0.924 (0.888 to 0.950) | 82.7% | 74.8% | 2.6% |

PatchCore minus CLIP (same frames): AUROC +0.046 (+0.028 to +0.069), recall +10.9 points (+7.1 to +15.6).
These intervals are exploratory: label/environment stretches have not been verified
as independent recordings. They are not recording-level uncertainty estimates.
The observed gain holds for hazards with at least 15 label/environment stretches (tape, trolley, debris, floor, cable, box)
and is absent for hazards CLIP already handles (humans, cones, objects on the robot).

**Robustness (PatchCore, threshold fixed from clean frames, 1,299 frames):**

| Condition | AUROC | Recall | False alarms |
|---|---|---|---|
| clean | 0.959 | 87.0% | 5.5% |
| motion blur 9 px | 0.953 | 88.9% | 10.2% |
| motion blur 25 px | 0.860 | 100% | 99.1% |
| darker (x0.5) | 0.953 | 83.0% | 4.0% |
| brighter (x1.6) | 0.963 | 90.2% | 9.5% |
| occlusion 10% | 0.688 | 100% | 100% |
| occlusion 25% | 0.625 | 100% | 100% |

Mild blur and lighting changes barely move the ranking, but a threshold calibrated once on clean frames
stops working under heavy blur or occlusion (the detector then flags nearly every frame).

**Other findings (CLIP embeddings, full test sequence):**

- *Transfer between environments:* a memory built in one environment still ranks frames reasonably elsewhere
  (AUROC 0.84 to 0.92 vs 0.93 to 0.95 at home), but its threshold flagged every normal frame in 5 of 6
  transfers. Thresholds need recalibration with normal frames from the new place.
- *Temporal smoothing* (causal mean over 60 frames): AUROC 0.925 to 0.936, accuracy 82.2% to 83.4%, at the
  cost of slower detection (median 18 to 37 frames) and fewer hazard stretches detected (95.4% to 85.4%).

**Decision layer (`app/config.json`):** Caution at 56.06 (95th percentile of clean validation scores), Halt at
60.55 (lowest score where at least 99% of flagged frames were real hazards). Checked on held-out label/environment stretch
halves: Halt precision 97.8% to 99.3%, 0.9% to 2.9% of normal frames reaching Halt, 66% to 72% of hazard
frames reaching Halt.

**Camera-health check:** falsely flags 3.3% of held-out clean frames (exploratory cross-fit over label/environment stretches) and
catches brighter, darker and occluded frames (99.8% to 100%). **It does not reliably catch blur** (25.6% of
heavy blur at 5% false flags), so the blur check is switched off.

## Limitations

- One run with one sample of 600 training frames, on a laptop CPU. Variation across training samples and
  seeds is not measured.
- Nine hazard classes (door, water, misc, clutter, sawdust, shard, foam, screws, cellophane) have only 1 or 2
  label/environment stretches in the test sample, so their per-class numbers are anecdotal. Sawdust and shards are
  not detected by either method.
- The heatmap and the region box are qualitatively plausible but **not quantitatively validated**:
  Hazards&Robots has no pixel masks (PRO and pixel-AUROC need masks).
- The robustness study covers PatchCore only; the black-square occlusion is a harsh case.
- The historical baseline Halt decision is per-frame; configurable persistence is now available in clip processing.
  Research-window FPS is not established, so event delays remain sampled-frame counts.
- The comparison with the dataset authors' published baseline has not been matched to their exact protocol,
  so it is not claimed here.
- PatchCore temporal results now cover a small exploratory sample of six hazard onsets;
  independent recording-level validation remains. Original Corridors/Factory/Tunnel transfer is now measured
  with both WRN50 and CLIP; both source thresholds fail on target normal frames.
- The `Dockerfile` is untested.

## Reproduce

    1. pip install -r requirements.txt
    2. python scripts/download_hazards_robots.py        (about 0.8 GB; unzip as described in docs/phase1_setup.md)
    3. CLIP-embedding experiments: scripts/phase2_*.py and scripts/phase3_*.py
    4. python scripts/fetch_raw_subset.py --dest C:\hazards_raw_subset     (about 0.5 GB, read from Zenodo)
    5. python scripts/phase4_patchcore_raw.py --dest C:\hazards_raw_subset  (about 1 hour on a laptop CPU)
       python scripts/phase4_bootstrap.py
    6. python scripts/phase5_robustness.py --dest C:\hazards_raw_subset --ckpt <path to model.ckpt>
    7. python scripts/make_thresholds.py --dest C:\hazards_raw_subset --ckpt <path to model.ckpt>
       python scripts/phase6_gate_eval.py --dest C:\hazards_raw_subset --write

## PatchCore temporal experiment

    python -m experiments.run_temporal --dest C:\hazards_raw_subset --plan-only
    python -m experiments.run_temporal --dest C:\hazards_raw_subset --smoke
    python -m experiments.run_temporal --dest C:\hazards_raw_subset

The runner prepares complete, non-overlapping sequences, resumes model scoring,
and saves a raw/mean/median/EMA comparison with checkpoint/input hashes.
It does not tune deployment settings. The [completed temporal study](docs/temporal_results.md)
reports fewer false Halts at a delay/recall cost on six hazard onsets.
See [the experiment guide](docs/architecture.md)
for artifacts, offline mode and evaluation limitations.

## Calibration data audit

    python -m experiments.split_audit --dest C:\hazards_raw_subset

The [audit and calibration protocol](docs/calibration_protocol.md) documents why
current results are exploratory and the recording provenance/untouched data needed
for independent evaluation. It also defines and validates a proposed split manifest.

## Run the dashboard

    pip install fastapi uvicorn python-multipart
    python -m uvicorn app.main:app --port 8000        then open http://127.0.0.1:8000

Set `MOCK=1` to run with a fake model (scores are meaningless) when no checkpoint is available.
`PATCHCORE_CKPT` overrides the checkpoint path in `app/config.json`.

The dashboard accepts images and video clips. Open **Analyse a video clip** to select
causal smoothing and Normal/Caution/Halt persistence, then inspect each sampled frame
on the timeline. Raw scores, smoothed scores, FSM states and camera-health-adjusted
commands are shown separately. Every upload starts with fresh temporal/FSM state.

`POST /predict/clip` accepts multipart `file` plus `method` (`raw`, `mean`, `median`,
`ema`), `window`, `alpha`, `caution_frames`, `halt_frames`, `release_frames`,
`frame_step` and `max_frames`. Defaults use raw scores, persistence of one analysed
frame, every third source frame and at most 60 analysed frames. Limits: 50 MB,
120 analysed frames and 16 megapixels per source frame. Supported containers are
MP4, AVI, MOV, MKV and WebM, subject to installed decoder support.

This is bounded clip processing, not live camera streaming. Results arrive when
processing finishes. Timing uses container FPS and is approximate for variable-rate
videos. A frame-limit notice identifies partial clips. Settings are experimental;
independent deployment calibration remains pending.

## Tests and CI

`pip install -r requirements-ci.txt` then `pytest -q`. The tests cover the API (with the fake model), the
camera-health logic, the Halt calibration and the image degradations; they need no model and no dataset.
GitHub Actions runs them on every push (`.github/workflows/tests.yml`).

## Repository layout

    app/            FastAPI service, camera-health module, dashboard page, calibrated thresholds
    experiments/    shared sequence planning, inference, caching and evaluation
    scripts/        command-line experiments (phase2 to phase7)
    results/        small CSV and JSON outputs of each experiment
    tests/          pytest suite
    docs/           proposal, setup walkthrough and architecture/experiment guide

## Data and licences

- Hazards&Robots: CC-BY-4.0, https://zenodo.org/records/7859211 . Not redistributed in this repository.
- MVTec AD: CC BY-NC-SA 4.0 (non-commercial), used for the declared bottle/cable/carpet reference and robustness study.

## References

- Roth, K., Pemula, L., Zepeda, J., Schoelkopf, B., Brox, T., Gehler, P. (2022). Towards Total Recall in
  Industrial Anomaly Detection (PatchCore). CVPR 2022. arXiv:2106.08265.
- Akcay, S. et al. (2022). Anomalib: A Deep Learning Library for Anomaly Detection. IEEE ICIP 2022.
- Mantegazza, D., Xhyra, A., Gambardella, L. M., Giusti, A., Guzzi, J. (2023). Hazards&Robots: A dataset for
  visual anomaly detection in robotics. Data in Brief 48, 109264. doi:10.1016/j.dib.2023.109264.
- Mantegazza, D., Redondo, C., Espada, F., Gambardella, L. M., Giusti, A., Guzzi, J. (2022). Sensing anomalies
  as potential hazards: datasets and benchmarks. Towards Autonomous Robotic Systems (TAROS), Springer,
  pp. 205 to 219.
- Wozniak, P., Krzeszowski, T. (2026). Patch Memory Bank k-NN for Semi-supervised Visual Hazard Detection in
  Indoor Mobile Robots. ICCS 2026 Workshops. https://zenodo.org/records/19475791
- Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. (2019). MVTec AD: A Comprehensive Real-World Dataset
  for Unsupervised Anomaly Detection. CVPR 2019.

## Extended proposal studies

See [completed measurements and reproduction](docs/completed_studies.md) and
[the requirement tracker](docs/expose_progress.md). These include temporal corruption
experiments, MVTec localization, original-scenario transfer, CPU runtime profiling,
TypeScript dashboard checks and offline experiment tracking. Independent robot
policy calibration remains blocked on recording provenance and untouched data.

Read the [experimental report](docs/project_report.md) for the hypotheses, measured
findings, corrected literature scope and remaining validation requirements.
