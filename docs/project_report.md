# Visual anomaly detection for robotic perception: experimental report

Status: measured development report, 19 November 2026. Independent deployment
validation and the exact published-baseline comparison remain incomplete.
The [requirement tracker](expose_progress.md) records these distinctions.

## Research question and reused components

The project tests whether an existing normal-feature memory model remains useful
for robot-camera anomaly detection when observations are temporally correlated,
the camera view degrades, or the robot moves to a new scenario. PatchCore,
pretrained WRN50 and CLIP encoders, anomalib, and the datasets are reused.
The contribution is the evaluation and decision-interface integration described
in the [literature gap analysis](literature_gap.md), not a new architecture.

There are two distinct Hazards&Robots releases in the experiments. The v3.1
Corridors data support the baseline, temporal and robustness studies. The v1
Corridors/Factory/Tunnel release supports actual cross-scenario transfer.
Within-Corridors environment changes must not be renamed Tunnel/Factory transfer.

## Experimental evidence

The v3.1 evenly spaced 5,194-frame comparison gives image AUROC 0.961 for
PatchCore trained on 600 normal images, versus 0.915 for CLIP cosine 1-NN using
the same memory images. These are internal comparisons on matched sampled
frames. Existing bootstrap intervals group label/environment stretches, whose
independence as recordings is unverified; they should not be interpreted as
recording-level confidence intervals.

A separate MVTec reference uses bottle, cable and carpet. Clean image AUROC is
1.000, 0.985 and 0.984 respectively. Corresponding AUPRO is 0.921, 0.899 and 0.928.
This demonstrates the implementation's detection/localization behavior on
industrial images. It is neither a full 15-category benchmark nor a controlled
estimate of a causal domain gap. Category coverage, training distributions and
anomaly types differ from the robot study.

The temporal study comprises 18 windows and six hazard onsets. Raw scoring
produces three false Halt episodes and a median four-sampled-frame Halt delay.
Median-5 produces one false episode and six frames of delay; mean-5 produces
one and seven; EMA-0.2 produces one and 8.5. All detect six onsets, while
hazard-frame recall decreases with stronger smoothing. The evidence supports
an alarm-stability/delay trade-off on these windows, not universal superiority.

The full temporal robustness extension measures eight corruptions on the same
2,700 frames under persistent and burst schedules. Persistent 9-pixel motion blur
raises raw false Halt episodes to eight; median-5 reduces them to one, adding
two sampled frames of median delay. Persistent heavy motion blur and occlusion
drive nearly all normal frames above Caution. Smoothing cannot remove sustained
distribution shift. Some illumination changes improve AUROC while worsening
fixed-threshold false-positive rate: the hypothesis that every degradation must
lower ranking performance is not supported. Both ranking and operating-point
metrics are needed.

Cross-scenario CLIP results use a frozen 600-image normal Corridors memory and a
threshold from 200 normal source validation images. Image AUROC is 0.7905 on
719 Corridors frames, 0.4109 on 241 Factory frames and 0.6596 on 2,284 Tunnel
frames. Every Factory/Tunnel frame exceeds the fixed source threshold, including
every normal frame. A perfect target hazard recall here does not imply useful
detection. This global-feature baseline fails to separate novelty of scene
from novelty of hazard at that operating point.

The matched WRN50 PatchCore run is complete: AUROC is 0.8842 in Corridors,
0.2712 in Factory and 0.7497 in Tunnel. Both target scenarios again have 100%
normal-frame false positives at the frozen source threshold. WRN50 ranks better
than CLIP in Corridors and Tunnel but worse in Factory. This does not isolate a
backbone effect: patch-level PatchCore and global-feature CLIP also differ in
memory construction and score aggregation. Scores retain their source orientation;
no target-label-based inversion or threshold recalibration was performed.

| Method | Corridors AUROC | Factory AUROC | Tunnel AUROC |
| --- | ---: | ---: | ---: |
| WRN50 PatchCore | 0.8842 | 0.2712 | 0.7497 |
| CLIP global 1-NN | 0.7905 | 0.4109 | 0.6596 |

![Matched scenario comparison](../results/scenario_comparison/comparison.png)


The MVTec corruption study also includes localization metrics. For example,
carpet AUPRO falls from 0.928 clean to 0.269 under 25% occlusion. Corruptions
are treated as nuisance changes; original defect masks and image labels remain
the target even when occlusion hides a defect. These tests measure robustness
to degraded observations, not recognition of occlusion as a newly annotated defect.

## Decision layer and demonstrator

The API exposes frame and bounded clip processing, causal aggregation, three-state
persistence, heatmaps and camera-health information. The React/TypeScript
dashboard lets users inspect sampled clip frames and the raw-score, smoothed-score,
FSM and camera-adjusted decisions separately. This is a behaviour-recommendation
demonstration; it has not been connected to a physical robot controller.

An exploratory 80-setting FSM study and two-fold window cross-fit are complete.
The calibration fold's delay constraint failed in one fold; fallback was recorded
rather than presented as a successful constrained policy. The HALT-F1 objective
is now implemented with tie-safe threshold selection. It has not been fitted
on a verified independent calibration split or deployed in the API.

On the current CPU, 30 warmed frame analyses give median 454 ms and p95 484 ms.
Peak sampled process RSS is approximately 1.09 GiB. These measurements exclude
HTTP upload and video decoding. Model initialization took 15.23 seconds and can
include cache/network checks. A low-latency robot control claim is not established.

An earlier run had median 233 ms. Both summaries are retained in results/runtime.
The variation's cause was not isolated, so a stable performance guarantee or a
causal performance effect from the display fix is not claimed. The full-frame
overlay alignment fix preserves model preprocessing and has a border regression test.

## Reproducibility and validation

[Completed-study protocols](completed_studies.md) provide commands and artifact
links. Data preparation checks archive CRCs and content hashes. Scoring caches
record inputs, checkpoints and implementation identities. The source scenario
manifest is retained in [results/scenario_data](../results/scenario_data).
[Environment metadata](../results/environment/packages.json) records package
versions; it is not a portable dependency lock.

The Python suite passes 107 tests, including altered-file, cross-split-content,
target-memory and path-containment regression checks. TypeScript compiles and
the mock-model browser check passes image upload, clip analysis, timeline
selection and desktop/mobile layouts. Real-model scoring and runtime runs
provide separate inference checks. W&B tracking is local/offline.

## Unresolved requirements and limits

The proposal's autoencoder comparison requires the corrected metric and
[matched protocol](baseline_protocol.md). Sampling a subset from the original release does not reproduce a full
published test evaluation. No superiority claim against its published number
is made.

The existing robot Halt threshold used test labels, and previously evaluated
frames cannot be made untouched by a new random split. The user confirmed on 19 November 2026 that no new recordings are available.
Recording identities, an independent labelled calibration set and untouched labelled test recordings
are required to complete HALT-F1 policy validation, including the camera-health
gate. The [exposure audit](calibration_protocol.md) specifies the acceptance
criteria. Scenario archive split names alone do not establish recording
independence.

Docker is unavailable locally, so its build/run is unverified. Local model
experiments use Python 3.13; the proposal's Python 3.12 runtime has not been
validated. Source FPS is not established for the temporal research windows;
delays remain sampled-frame counts. Results use one seed and small sampled
datasets, without claims of significance from correlated frames.

The present findings support a practical conclusion: smoothing can stabilize
brief alarms at a measurable delay cost, while scene changes and sustained
camera degradation require more than smoothing or a fixed source threshold.
They do not establish a deployable robot safety policy.
